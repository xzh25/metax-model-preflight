#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "${script_dir}/.." && pwd)"
venv_dir="${METAX_PREFLIGHT_VENV:-${project_root}/.venv}"
host_python="${METAX_PREFLIGHT_PYTHON:-python3}"
constraints_file="${project_root}/constraints/cpu.txt"

if [[ "${venv_dir}" == "/" || "${venv_dir}" == "${project_root}" ]]; then
  echo "Refusing to use a broad directory as METAX_PREFLIGHT_VENV: ${venv_dir}" >&2
  exit 64
fi

if [[ ! -f "${project_root}/pyproject.toml" || ! -f "${constraints_file}" ]]; then
  echo "Project metadata or CPU constraints are missing under ${project_root}" >&2
  exit 66
fi

if [[ -e "${venv_dir}" && ! -x "${venv_dir}/bin/python" ]]; then
  echo "Existing path is not a usable Python virtual environment: ${venv_dir}" >&2
  echo "Choose another path with METAX_PREFLIGHT_VENV; nothing was overwritten." >&2
  exit 73
fi

if [[ ! -x "${venv_dir}/bin/python" ]]; then
  if ! command -v "${host_python}" >/dev/null 2>&1; then
    echo "Python interpreter not found: ${host_python}" >&2
    exit 69
  fi
  echo "Creating CPU development environment at ${venv_dir}"
  "${host_python}" -m venv "${venv_dir}"
else
  echo "Reusing CPU development environment at ${venv_dir}"
fi

venv_python="${venv_dir}/bin/python"

echo "Installing the project and CPU development dependencies"
"${venv_python}" -m pip install \
  --disable-pip-version-check \
  --no-input \
  --constraint "${constraints_file}" \
  --editable "${project_root}[dev]"

if [[ "${METAX_PREFLIGHT_SKIP_CHECK:-0}" == "1" ]]; then
  echo "CPU checks skipped because METAX_PREFLIGHT_SKIP_CHECK=1"
else
  METAX_PREFLIGHT_PYTHON="${venv_python}" \
    bash "${project_root}/scripts/check_cpu.sh"
fi

echo
echo "CPU bootstrap complete."
echo "Activate with: source ${venv_dir}/bin/activate"
echo "Stop after CPU/static checks; do not run GPU validation until C500 is enabled."
