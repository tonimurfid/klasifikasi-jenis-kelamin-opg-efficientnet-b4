#!/usr/bin/env bash
# Environment setup only: never starts training or changes dataset/configuration.
set -euo pipefail

usage() {
    printf '%s\n' \
        'Usage: bash implementation/scripts/setup_uv.sh [--backend cu124|cpu] [--python 3.12] [--help]' \
        'Default: cu124 (requires a compatible NVIDIA driver). Install uv beforehand.' \
        'Existing .venv is reused, never deleted. Do not rerun during a frozen study.'
}

backend=cu124
python_version=3.12
while (($#)); do
    case "$1" in
        --backend|--python)
            if (($# < 2)); then usage >&2; exit 2; fi
            if [[ "$1" == --backend ]]; then backend=$2; else python_version=$2; fi
            shift 2 ;;
        --help|-h) usage; exit 0 ;;
        *) printf 'Unknown argument: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done
case "$backend" in cpu|cu124) ;; *) usage >&2; exit 2 ;; esac
case "$python_version" in 3.12) ;; *) printf 'Use Python 3.12 for the verified primary dependency versions.\n' >&2; exit 2 ;; esac
if ! command -v uv >/dev/null 2>&1; then
    printf 'uv is not installed. See https://docs.astral.sh/uv/getting-started/installation/\n' >&2
    exit 1
fi

implementation_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
environment_dir="$implementation_dir/.venv"
if [[ -e "$implementation_dir/configs/experiment_frozen.yaml" ]] ||
   compgen -G "$implementation_dir/outputs/study_*" >/dev/null; then
    printf 'Frozen study detected; refusing to change its environment.\n' >&2
    exit 1
fi
if [[ -e "$environment_dir" ]]; then
    if [[ ! -f "$environment_dir/pyvenv.cfg" || ! -x "$environment_dir/bin/python" ]]; then
        printf 'Existing .venv is not a usable virtual environment; inspect it manually.\n' >&2
        exit 1
    fi
else
    uv venv --python "$python_version" "$environment_dir"
fi

"$environment_dir/bin/python" - "$python_version" <<'PY'
import sys
expected = tuple(map(int, sys.argv[1].split('.')))
if sys.version_info[:2] != expected:
    raise SystemExit(f'Existing environment uses {sys.version_info[:2]}, requested {expected}. Nothing installed.')
PY

# Explicit backend prevents accidentally installing CPU wheels on the GPU server.
# No cache limits duplicate disk usage. Additional primary versions match CPU checks.
uv pip install --no-cache --python "$environment_dir/bin/python" \
    --torch-backend "$backend" --editable "$implementation_dir[ml]" \
    'numpy==2.5.2' 'Pillow==12.3.0' 'PyYAML==6.0.3'
uv pip check --python "$environment_dir/bin/python"

"$environment_dir/bin/python" - "$backend" <<'PY'
import json
import sys
import torch
import torchvision
from torchvision.ops import nms

backend = sys.argv[1]
expected_suffix = '+' + backend
if torch.__version__ != '2.5.1' + expected_suffix:
    raise SystemExit(f'Unexpected torch build: {torch.__version__}')
if torchvision.__version__ != '0.20.1' + expected_suffix:
    raise SystemExit(f'Unexpected torchvision build: {torchvision.__version__}')
if backend != 'cpu' and not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable. Check GPU allocation/driver; no automatic CPU fallback.')
device = torch.device('cuda' if backend != 'cpu' else 'cpu')
# Small actual device operation and torchvision compiled-operator compatibility check.
x = torch.ones(2, 2, device=device)
assert (x @ x).sum().item() == 8
nms(torch.tensor([[0., 0., 1., 1.]], device=device), torch.ones(1, device=device), .5)
print(json.dumps({
    'python': sys.version.split()[0], 'torch': torch.__version__,
    'torchvision': torchvision.__version__, 'cuda_runtime': torch.version.cuda,
    'device': str(device),
    'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
    'status': 'setup_verified_no_training_started',
}, indent=2))
PY
printf '\nSetup complete. Next: follow implementation/RUNBOOK_GPU.md (validate and preflight).\n'
