#!/usr/bin/env bash
# Run from a CANN-enabled shell for hardware checks. CPU mode exercises contracts only.
set -euo pipefail
cd "$(dirname "$0")/.."
target=${1:-npu}
case "$target" in
  npu|cpu) ;;
  *) echo "usage: $0 [cpu|npu]" >&2; exit 2 ;;
esac

venv=".cache/ascend-$target"
if [[ ! -x "$venv/bin/python" ]]; then
  uv venv --python 3.12 "$venv"
fi
source "$venv/bin/activate"
uv pip install --python "$venv/bin/python" --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu
uv pip install --python "$venv/bin/python" numpy pytest pyyaml setproctitle psutil safetensors nvidia-ml-py pyzmq msgspec einops tqdm
# Keep the CANN paths inherited from the launcher. Do not mask a stale worker install.
uv pip install --python "$venv/bin/python" --no-deps --no-sources \
  -e ./phyai -e ./phyai-kernel -e ./phyai-utils-tools
report_dir=$(mktemp -d ".cache/ascend-${target}-run.XXXXXXXX")
run_id=$(basename "$report_dir")
echo "Writing Ascend reports to $report_dir"

run_npu_check() {
  local log="$report_dir/$1.log"
  shift
  # Native warnings written directly to stderr bypass Python warning filters.
  TORCH_NPU_DISABLED_WARNING=0 "$@" 2>&1 | tee "$log" || return 1
  if grep -Ei 'fall[ -]?back to (run on )?(the )?CPU\b|npu_cpu_fallback' "$log" >&2; then
    echo "CPU fallback detected in $log" >&2
    return 1
  else
    [[ $? == 1 ]]
  fi
}

python scripts/check_ascend_install.py --run-id "$run_id" --output "$report_dir/install.json"
python scripts/check_ascend_cosmos3.py --device cpu --run-id "$run_id" \
  --reference "$report_dir/cosmos3.safetensors" --output "$report_dir/cosmos3-cpu.json"
python scripts/check_ascend_staged.py --device cpu --run-id "$run_id" \
  --output "$report_dir/staged-cpu.json"
python scripts/check_ascend_fp8.py --device cpu --run-id "$run_id" \
  --output "$report_dir/fp8-cpu.json"
if [[ "$target" == cpu ]]; then
  python -m pytest --noconftest --import-mode=prepend -q \
    phyai/tests/kernel/test_{arch,ascend,catalog,library,selector}.py \
    phyai/tests/parallel/test_collectives.py phyai/tests/parallel/test_dist.py phyai/tests/parallel/test_sequence.py phyai/tests/server/test_cosmos_cfg_validation.py phyai/tests/utils/test_device.py phyai/tests/runtime/test_noise.py phyai/tests/runtime/test_policy_pair.py phyai/tests/runtime/test_versions.py phyai/tests/test_engine_updates.py phyai/tests/server/test_scheduling.py \
    phyai/tests/layers/linear/test_fp8_online.py
  python scripts/check_ascend.py --device cpu --run-id "$run_id" --output "$report_dir/kernels.json"
  torchrun --standalone --nproc-per-node=2 scripts/check_ascend_sequence.py --device cpu \
    --run-id "$run_id" --output "$report_dir/sequence-2.json"
  torchrun --standalone --nproc-per-node=2 benchmark/bench_hccl.py --cpu-smoke --run-id "$run_id" --output "$report_dir/gloo-2.json"
else
  # Base 2.11.0 can fail staged cross-stream graph capture; post4 is validated.
  uv pip install --python "$venv/bin/python" torch-npu==2.11.0.post4
  run_npu_check kernels python scripts/check_ascend.py --run-id "$run_id" --output "$report_dir/kernels.json"
  run_npu_check cosmos3-npu python scripts/check_ascend_cosmos3.py --device npu --run-id "$run_id" \
    --reference "$report_dir/cosmos3.safetensors" --output "$report_dir/cosmos3-npu.json"
  run_npu_check staged-npu python scripts/check_ascend_staged.py --device npu --run-id "$run_id" \
    --output "$report_dir/staged-npu.json"
  run_npu_check fp8-npu python scripts/check_ascend_fp8.py --device npu --run-id "$run_id" \
    --output "$report_dir/fp8-npu.json"
  # Shared hosts can block on reverse DNS during torchrun startup.
  run_npu_check sequence-2 python scripts/run_torch_distributed.py --standalone --nproc-per-node=2 \
    scripts/check_ascend_sequence.py --device npu --run-id "$run_id" --output "$report_dir/sequence-2.json"
  run_npu_check sequence-8 python scripts/run_torch_distributed.py --standalone --nproc-per-node=8 \
    scripts/check_ascend_sequence.py --device npu --tp 2 --run-id "$run_id" --output "$report_dir/sequence-8.json"
  status=0
  for ranks in 2 8; do
    run_npu_check "hccl-$ranks" python scripts/run_torch_distributed.py --standalone --nproc-per-node="$ranks" \
      benchmark/bench_hccl.py --run-id "$run_id" --output "$report_dir/hccl-$ranks.json" || status=1
  done
  exit "$status"
fi
