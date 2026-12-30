#!/usr/bin/env bash
# The test suite on a GPU, and a report of it to commit: `pixi run -e cuda test-cuda`.
# Exits with the status of pytest, or with 2 where PyTorch sees no GPU.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

if ! python -c 'import sys, torch; sys.exit(not torch.cuda.is_available())'; then
  echo "test-cuda: PyTorch sees no GPU here" >&2
  exit 2
fi

log="$(mktemp)"
trap 'rm -f "$log"' EXIT
python -m pytest -q -rfE -p no:cacheprovider tests 2>&1 | tee "$log"
status=${PIPESTATUS[0]}

commit="$(git describe --always --dirty --abbrev=40 --exclude='*')"
report="reports/cuda/$(date -u +%Y%m%d)_${commit:0:9}.txt"
{
  echo "commit  $commit"
  echo "date    $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  python - <<'PY'
import platform

import torch

gpu = torch.cuda.get_device_properties(0)
print(f"python  {platform.python_version()} on {platform.platform()}")
print(f"torch   {torch.__version__}, CUDA {torch.version.cuda}")
print(f"GPU     {gpu.name}, {gpu.total_memory / 2**30:.0f} GiB")
PY
  echo
  grep -E '^(FAILED|ERROR) ' "$log" | sort -u
  tail -n 1 "$log"
} | tee "$report"
exit "$status"
