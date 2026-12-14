#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

python_bin="${MIMIC_PYTHON:-python3}"
if [[ -z "${MIMIC_PYTHON:-}" && -x .venv/bin/python ]]; then
    python_bin="$PWD/.venv/bin/python"
fi

module=pack_seed
case "${1:-}" in
    manifest) module=prepare_seed; shift ;;
    pack) shift ;;
esac
exec "$python_bin" -u -m "multi_robot_mimic.$module" --config stage1/config.yaml "$@"
