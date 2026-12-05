#!/usr/bin/env bash
set -euo pipefail

# One-click runner for M5 Real DeepSeek DSpark Benchmark on Google Colab A100
# Usage (inside Colab VM):
#   bash scripts/colab_run_dspark.sh [target_model] [draft_model] [out_json]

TARGET_MODEL="${1:-Qwen/Qwen3-4B}"
DRAFT_MODEL="${2:-deepseek-ai/dspark_qwen3_4b_block7}"
OUT_JSON="${3:-results/dspark_a100_report.json}"

echo "=== [1/3] Checking GPU & Python environment ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python3 - <<'EOF'
import torch
print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda, "BF16:", torch.cuda.is_bf16_supported())
EOF

echo "=== [2/3] Ensuring dependencies (xxhash, flash-attn) ==="
pip install -q xxhash safetensors huggingface_hub transformers

python3 - <<'EOF'
import importlib.util, json, subprocess, sys, urllib.request, torch

if importlib.util.find_spec("flash_attn") is not None:
    import flash_attn
    print("flash_attn already installed:", flash_attn.__version__)
    sys.exit(0)

tv = ".".join(torch.__version__.split("+")[0].split(".")[:2])
cu_major = (torch.version.cuda or "12.4").split(".")[0]
py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
abi = "TRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "FALSE"
print(f"flash_attn missing; searching prebuilt wheel (torch={tv}, cu{cu_major}, {py_tag}, cxx11abi={abi}) ...")

candidate_urls = []
try:
    req = urllib.request.Request(
        "https://api.github.com/repos/Dao-AILab/flash-attention/releases?per_page=8",
        headers={"User-Agent": "nano-vllm-colab-setup"},
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        releases = json.loads(resp.read().decode("utf-8"))
    for rel in releases:
        for asset in rel.get("assets", []):
            name = asset.get("name", "")
            if (
                name.endswith("linux_x86_64.whl")
                and f"+cu{cu_major}torch{tv}" in name
                and f"cxx11abi{abi}" in name
                and f"-{py_tag}-{py_tag}-" in name
            ):
                candidate_urls.append(asset["browser_download_url"])
except Exception as e:
    print("GitHub API lookup warning:", e)

installed = False
for url in candidate_urls[:3]:
    print("Installing prebuilt wheel:", url)
    if subprocess.call([sys.executable, "-m", "pip", "install", "-q", url]) == 0:
        installed = True
        break

if not installed:
    print("No exact GitHub release wheel found; trying pip install flash-attn --no-build-isolation ...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "flash-attn", "--no-build-isolation"])

import flash_attn
print("flash_attn ready:", flash_attn.__version__)
EOF

echo "=== [3/3] Running M5 Real DSpark Benchmark ==="
PYTHONPATH=. python3 -u benchmarks/benchmark_dspark_a100.py \
    --target-model "$TARGET_MODEL" \
    --draft-model "$DRAFT_MODEL" \
    --max-tokens 128 \
    --prompts-per-domain 6 \
    --temperature 0.0 \
    --gpu-util 0.80 \
    --output "$OUT_JSON"
