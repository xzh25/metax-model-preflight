#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  METAX_PREFLIGHT_ENABLE_GPU=1 scripts/run_gpu_validation.sh MODEL [DOCTOR_OPTIONS...]

The wrapper owns --output-dir, --probe-hardware, and --run-runtime.
Use --capabilities PATH to provide a reviewed capability manifest.

Optional environment:
  METAX_PREFLIGHT_PYTHON       Python from the reviewed MetaX runtime
  METAX_PREFLIGHT_OUTPUT_DIR   New evidence directory; must not already exist
  METAX_PREFLIGHT_RUN_ID       Safe name used under artifacts/gpu/
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 64
fi

# The gate is checked before resolving paths, creating directories, importing Python,
# running mx-smi, or touching the model.
if [[ "${METAX_PREFLIGHT_ENABLE_GPU:-0}" != "1" ]]; then
  echo "GPU validation is locked." >&2
  echo "After C500 is explicitly enabled, rerun with METAX_PREFLIGHT_ENABLE_GPU=1." >&2
  exit 77
fi

model="$1"
shift
doctor_args=("$@")

for argument in "${doctor_args[@]}"; do
  case "${argument}" in
    --out*|--probe*|--run-r*)
      echo "The GPU wrapper owns option ${argument}; remove it from DOCTOR_OPTIONS." >&2
      exit 64
      ;;
    --allow*)
      echo "GPU validation refuses model downloads; prepare the model during CPU phase." >&2
      exit 64
      ;;
  esac
done

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "${script_dir}/.." && pwd)"

if [[ -n "${METAX_PREFLIGHT_PYTHON:-}" ]]; then
  python_bin="${METAX_PREFLIGHT_PYTHON}"
elif [[ -x "${project_root}/.venv/bin/python" ]]; then
  python_bin="${project_root}/.venv/bin/python"
else
  python_bin="python3"
fi

if ! command -v "${python_bin}" >/dev/null 2>&1 && [[ ! -x "${python_bin}" ]]; then
  echo "Python interpreter not found: ${python_bin}" >&2
  exit 69
fi

run_id="${METAX_PREFLIGHT_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
if [[ ! "${run_id}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "Unsafe METAX_PREFLIGHT_RUN_ID: ${run_id}" >&2
  exit 64
fi

output_dir="${METAX_PREFLIGHT_OUTPUT_DIR:-${project_root}/artifacts/gpu/${run_id}}"
if [[ "${output_dir}" == "/" || "${output_dir}" == "${project_root}" ]]; then
  echo "Refusing broad GPU output directory: ${output_dir}" >&2
  exit 64
fi
if [[ -e "${output_dir}" ]]; then
  echo "GPU output path already exists; refusing to overwrite evidence: ${output_dir}" >&2
  exit 73
fi

command=(
  "${python_bin}"
  -m metax_model_preflight
  doctor
  "${model}"
  --output-dir "${output_dir}"
  --probe-hardware
  --run-runtime
  "${doctor_args[@]}"
)

echo "GPU validation is explicitly unlocked."
echo "Evidence directory: ${output_dir}"
printf "Command:"
printf " %q" "${command[@]}"
printf "\n"

exec "${command[@]}"
