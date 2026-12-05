import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler_factory import build_scheduler
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.experimental.speculative.spec_runner import SpeculativeDecodeController, build_drafter


class LLMEngine:

    def __init__(self, model, **kwargs):
        """
        初始化整个推理引擎
        """
        config_fields = {field.name for field in fields(Config)}  # 筛选Config支持的参数
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}  # 过滤kwargs
        config = Config(model, **config_kwargs)  #真正创建配置
        Sequence.block_size = config.kvcache_block_size # Sequence类变量，所有Seqence公用的block_size
        
        self.ps = []  # 子进程
        self.events = [] # 进程间通信使用的Event
        ctx = mp.get_context("spawn")  # 指定python多进程使用"spawn"模式：创建全新的pythob进程

        # 创建子进程及其event,从1开始(0是主进程)
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)

        # 若启用有状态特征草稿器（如 DSpark），先加载草稿权重并注册 Target 捕获层，
        # 使 ModelRunner.allocate_kv_cache() 自动计入草稿模型显存，且 CUDA Graph 支持同步捕获。
        drafter = build_drafter(config)
        if drafter is not None and drafter.target_layer_ids is not None:
            config.spec_capture_layers = tuple(drafter.target_layer_ids)

        self.model_runner = ModelRunner(config, 0, self.events) # 创建rank0 ModelRunner
        if drafter is not None:
            drafter.bind_target_model(self.model_runner.model)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = build_scheduler(config)
        self.scheduler_backend = config.scheduler_backend
        self.spec_controller = SpeculativeDecodeController(config, drafter) if drafter is not None else None
        self.last_step_stats = None

        atexit.register(self.exit) #注册退出逻辑：python程序关闭时自动调用self.exit()


    def exit(self):
        """
        结束整个推理引擎（幂等，防止 atexit 重复清理或阻碍多实例显存回收）
        """
        atexit.unregister(self.exit)
        if getattr(self, "spec_controller", None) is not None:
            self.spec_controller.cleanup()
            del self.spec_controller
            self.spec_controller = None
        if getattr(self, "model_runner", None) is None:
            return
        self.model_runner.call("exit")
        del self.model_runner
        self.model_runner = None
        for p in self.ps:
            p.join()  # join:等待这个子进程真正退出
        self.ps.clear()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        """
        调用Scheduler的add方法，加入一个请求
        """
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)  #文本转token
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)


    def step(self):
        """
        ！核心！ 一次推理迭代
        """
        # Hybrid 分组执行路径：Decode 复用 CUDA Graph + Chunked Prefill 走 Eager
        if hasattr(self.scheduler, "schedule_hybrid"):
            return self._step_hybrid()

        # 在调度前记录等待状态：本轮完成的 Prefill 会从 waiting 移走
        observe_step = getattr(self.scheduler, "observe_step", None)
        waiting_prefill = bool(self.scheduler.waiting) if observe_step else False
        seqs, is_prefill = self.scheduler.schedule()
        previous_counts = [seq.num_completion_tokens for seq in seqs] if observe_step else None
        # mixed 模式下 is_prefill 表示使用变长执行路径；各请求的实际阶段看 seq.is_prefill
        self.last_step_stats = {
            "prefill_tokens": sum(seq.num_scheduled_tokens for seq in seqs if seq.is_prefill),
            "decode_tokens": sum(seq.num_scheduled_tokens for seq in seqs if not seq.is_prefill),
        }
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        # baseline 保留原接口：正数表示 Prefill token 数，负数表示 Decode 请求数
        # mixed 的正数表示本轮总 token 数；区分阶段请使用 last_step_stats

        # 投机解码路径：仅拦截纯 Decode 步（is_prefill=False），无草稿或熔断时无缝回退到 CUDA Graph
        if not is_prefill and self.spec_controller is not None:
            emitted = self.spec_controller.step_decode(seqs, self.scheduler, self.model_runner)
            if emitted is not None:
                self.last_step_stats["decode_tokens"] = emitted
                self.last_step_stats["spec_verified"] = True
                outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
                return outputs, -emitted

        start_offsets = (
            [seq.num_cached_tokens for seq in seqs]
            if (is_prefill and self.spec_controller is not None)
            else None
        )

        # 所有进程执行一次推理
        token_ids = self.model_runner.call("run", seqs, is_prefill)

        # 更新请求状态，判断是否结束
        self.scheduler.postprocess(seqs, token_ids, is_prefill)

        # 同步有状态草稿器（如 DSpark）上下文：覆盖 Prefill 与熔断回退 Decode 两条路径
        if self.spec_controller is not None:
            if is_prefill:
                self.spec_controller.on_prefill_step(
                    seqs,
                    self.model_runner.last_captured_hidden,
                    start_offsets,
                    self.scheduler.block_manager,
                )
            else:
                self.spec_controller.on_fallback_decode_step(
                    seqs,
                    self.model_runner.last_captured_hidden,
                )

        if observe_step:
            # Token 已经可供引擎处理，记录真实相邻输出间隔；采样结果已同步到 CPU
            observe_step(seqs, previous_counts, perf_counter(), waiting_prefill)
            self.last_step_stats["prefill_budget"] = self.scheduler.last_prefill_budget
            self.last_step_stats["next_prefill_budget"] = self.scheduler.controller.current_budget
            self.last_step_stats["ema_itl_ms"] = self.scheduler.controller.ema_itl_ms

        # 只返回已经完成的请求
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens

    def _step_hybrid(self):
        """
        Hybrid 分组执行：同一 Step 内 Decode 优先走 CUDA Graph，Chunked Prefill 走 Eager。
        """
        waiting_prefill = bool(self.scheduler.waiting)
        decode_seqs, prefill_seqs = self.scheduler.schedule_hybrid()

        prefill_tokens = sum(seq.num_scheduled_tokens for seq in prefill_seqs)
        decode_tokens = len(decode_seqs)
        self.last_step_stats = {
            "prefill_tokens": prefill_tokens,
            "decode_tokens": decode_tokens,
            "decode_used_graph": bool(
                decode_seqs and not self.model_runner.enforce_eager and len(decode_seqs) <= 512
            ),
        }

        if decode_seqs:
            previous_counts = [seq.num_completion_tokens for seq in decode_seqs]
            emitted = None
            if self.spec_controller is not None:
                emitted = self.spec_controller.step_decode(decode_seqs, self.scheduler, self.model_runner)
            if emitted is not None:
                decode_tokens = emitted
                self.last_step_stats["decode_tokens"] = emitted
                self.last_step_stats["decode_used_graph"] = False
                self.last_step_stats["spec_verified"] = True
            else:
                decode_token_ids = self.model_runner.call("run", decode_seqs, False)
                self.scheduler.postprocess(decode_seqs, decode_token_ids, False)
                if self.spec_controller is not None:
                    self.spec_controller.on_fallback_decode_step(
                        decode_seqs,
                        self.model_runner.last_captured_hidden,
                    )
            self.scheduler.observe_step(decode_seqs, previous_counts, perf_counter(), waiting_prefill)

        if prefill_seqs:
            prefill_start_offsets = (
                [seq.num_cached_tokens for seq in prefill_seqs]
                if self.spec_controller is not None
                else None
            )
            prefill_token_ids = self.model_runner.call("run", prefill_seqs, True)
            self.scheduler.postprocess(prefill_seqs, prefill_token_ids, True)
            if self.spec_controller is not None:
                self.spec_controller.on_prefill_step(
                    prefill_seqs,
                    self.model_runner.last_captured_hidden,
                    prefill_start_offsets,
                    self.scheduler.block_manager,
                )

        self.last_step_stats["prefill_budget"] = self.scheduler.last_prefill_budget
        self.last_step_stats["next_prefill_budget"] = self.scheduler.controller.current_budget
        self.last_step_stats["ema_itl_ms"] = self.scheduler.controller.ema_itl_ms

        all_seqs = decode_seqs + prefill_seqs
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in all_seqs if seq.is_finished]
        # 纯 Decode 步沿用负数约定，含 Prefill 或混合步返回正的总 Token 数
        num_tokens = (prefill_tokens + decode_tokens) if prefill_seqs else -decode_tokens
        return outputs, num_tokens


    def is_finished(self):
        return self.scheduler.is_finished()


    def generate(
            self,
            prompts: list[str] | list[list[int]],
            sampling_params: SamplingParams | list[SamplingParams],
            use_tqdm: bool = True
    ) -> list[dict]:
        """
        完整生成流程（包含多次step）
        """
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
            #sampling_params如果是列表：各请求用各自的参数；不是列表：简单让所有请求共用一个参数

        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)  #添加请求

        outputs = {} #接收输出

        prefill_throughput = decode_throughput = 0. # 初始化吞吐量

        while not self.is_finished():
            t = perf_counter() # 记录开始时间

            # 进行一次推理(prefill/decode)
            output, num_tokens = self.step()

            # 计算吞吐量：num_tokens > 0说明是prefill, < 0说明是decode阶段
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)

            if self.scheduler_backend in ("mixed", "budgeted", "hybrid"):
                # 混合批次只有一次共同耗时，不能分别计算 Prefill 和 Decode 吞吐
                pbar.set_postfix({
                    "Mixed": f"{int(abs(num_tokens) / (perf_counter() - t))}tok/s",
                    "P/D tokens": f'{self.last_step_stats["prefill_tokens"]}/{self.last_step_stats["decode_tokens"]}',
                })
            else:
                pbar.set_postfix({
                    "Prefill": f"{int(prefill_throughput)}tok/s",
                    "Decode": f"{int(decode_throughput)}tok/s",
                })

            # 收集已完成请求(注意step中只返回已完成的请求)
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids  
                pbar.update(1)

        pbar.close()
        # 按seq_id恢复顺序，outputs由dict变为下标序的list
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        # token转文本
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs



