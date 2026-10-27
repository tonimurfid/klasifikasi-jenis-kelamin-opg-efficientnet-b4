#!/usr/bin/env bash
# Clone -> this script -> inspect reports. No research training/tuning/test evaluation.
set -euo pipefail

usage() {
    printf '%s\n' \
        'Usage: bash implementation/scripts/bootstrap_smoke.sh [--cpu] [--batch-size N] [--skip-setup] [--skip-download]' \
        'Default: CUDA 12.4, batch 8; CPU default batch 1.' \
        'Installs uv if missing, sets up Python, downloads frozen private HF dataset,' \
        'verifies image hashes, then runs one train-only batch per source.' \
        'HF login is prompted if needed. No tokens accepted as command-line arguments.'
}
backend=cu124
device=cuda
batch_size=
skip_setup=false
skip_download=false
while (($#)); do
    case "$1" in
        --cpu) backend=cpu; device=cpu; shift ;;
        --batch-size)
            if (($# < 2)); then usage >&2; exit 2; fi
            batch_size=$2; shift 2 ;;
        --skip-setup) skip_setup=true; shift ;;
        --skip-download) skip_download=true; shift ;;
        --help|-h) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
if [[ -z "$batch_size" ]]; then
    if [[ "$device" == cuda ]]; then batch_size=8; else batch_size=1; fi
fi
if [[ ! "$batch_size" =~ ^[1-9][0-9]*$ ]] || ((batch_size > 128)); then
    printf 'Batch size must be an integer from 1 through 128.\n' >&2; exit 2
fi
implementation_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo_dir=$(cd -- "$implementation_dir/.." && pwd)
cd -- "$repo_dir"

# Setup/download must not mutate an environment or dataset belonging to a study.
if [[ -e "$implementation_dir/configs/experiment_frozen.yaml" ]] ||
   compgen -G "$implementation_dir/outputs/study_*" >/dev/null; then
    printf 'Frozen configuration/study detected. Use the manual runbook; bootstrap is for fresh setup only.\n' >&2
    exit 1
fi
if ! command -v uv >/dev/null 2>&1; then
    if [[ -x "$HOME/.local/bin/uv" ]]; then
        export PATH="$HOME/.local/bin:$PATH"
    else
        command -v curl >/dev/null || { printf 'Install curl first.\n' >&2; exit 1; }
        printf 'Installing uv from the official Astral installer (no shell profile changes).\n'
        curl --proto '=https' --tlsv1.2 -LsSf https://astral.sh/uv/install.sh |
            env UV_UNMANAGED_INSTALL="$HOME/.local/bin" sh
        export PATH="$HOME/.local/bin:$PATH"
    fi
fi
if [[ "$skip_setup" == false ]]; then
    bash "$implementation_dir/scripts/setup_uv.sh" --backend "$backend"
fi
python_bin="$implementation_dir/.venv/bin/python"
if [[ ! -x "$python_bin" ]]; then printf 'Missing environment. Run without --skip-setup.\n' >&2; exit 1; fi
"$python_bin" - "$device" <<'PY'
import sys
import torch
if sys.argv[1] == 'cuda' and not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable. Check driver/GPU allocation, or explicitly use --cpu.')
PY

if [[ "$skip_download" == false ]]; then
    hf_cli() { uv tool run --from 'huggingface_hub>=1,<3' hf "$@"; }
    if ! hf_cli auth whoami >/dev/null 2>&1; then
        if [[ ! -t 0 ]]; then
            printf 'HF authentication required. Log in beforehand or provide HF_TOKEN through a secret environment variable.\n' >&2
            exit 1
        fi
        printf 'Login with an HF account/token with read access to the private dataset.\n'
        hf_cli auth login
    fi
    hf_cli download tonimurfid/dental-panoramic-adult-qc-frozen-v1 \
        --repo-type dataset \
        --revision 06aef139164433fbb7b1005cab53bb1b126725c2 \
        --local-dir "$repo_dir/dataset_filtered_final"
fi

# Use committed diagnostic YAML, not operator-edited server/frozen settings.
config="$implementation_dir/configs/preflight.yaml"
mkdir -p "$implementation_dir/outputs/bootstrap"
log_dir=$(mktemp -d "$implementation_dir/outputs/bootstrap/run_XXXXXXXX")
trap 'printf "Bootstrap stopped (line %s). Inspect logs: %s\n" "$LINENO" "$log_dir" >&2' ERR
printf 'Logs: %s\n' "$log_dir"
"$python_bin" -m opg validate --config "$config" --verify-images 2>&1 | tee "$log_dir/validate.log"
for source in fkg_ub iium; do
    "$python_bin" -m opg preflight --config "$config" --source "$source" \
        --device "$device" --batch-size "$batch_size" --check-checkpoint \
        2>&1 | tee "$log_dir/preflight_$source.log"
done
printf '\nSUCCESS: frozen dataset validated; both train-only smoke tests passed.\nLogs: %s\n' "$log_dir"
printf 'Structured reports: implementation/outputs/preflight/<run_id>/report.json\n'
printf 'No tuning, final training, test predictions, or configuration freeze performed.\n'
