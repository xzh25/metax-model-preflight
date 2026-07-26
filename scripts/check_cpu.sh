#!/usr/bin/env bash
set -euo pipefail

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

# A CPU check remains CPU-only even if the caller's shell previously unlocked GPU work.
export METAX_PREFLIGHT_ENABLE_GPU=0
export PYTHONDONTWRITEBYTECODE=1

cd "${project_root}"

lint_targets=("src")
for candidate in tests examples scripts tools; do
  if [[ -d "${candidate}" ]]; then
    lint_targets+=("${candidate}")
  fi
done

echo "Running ruff"
"${python_bin}" -m ruff check "${lint_targets[@]}"

if [[ -d "tests" ]]; then
  echo "Running CPU tests"
  pytest_args=(-m "not gpu")
  if [[ -d "tests/gpu" ]]; then
    pytest_args+=(--ignore="tests/gpu")
  fi
  "${python_bin}" -m pytest "${pytest_args[@]}"
else
  echo "No tests/ directory exists yet; pytest was not run."
fi

echo "Checking CLI entry points without probing hardware"
"${python_bin}" -m metax_model_preflight --help >/dev/null
"${python_bin}" -m metax_model_preflight lint --help >/dev/null
"${python_bin}" -m metax_model_preflight doctor --help >/dev/null
"${python_bin}" -m metax_model_preflight export-support --help >/dev/null

echo "CPU checks passed. GPU validation was not executed."
