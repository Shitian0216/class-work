#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

mode=getup
config=stage3/config.yaml
case "${1:-}" in
    forecast) mode=forecast; config=stage3/forecast.yaml; shift ;;
    getup) shift ;;
esac
exec bash stage2/run.sh --config "$config" --inherit-resume-config \
    --output "runs/stage3_${mode}_$(date +%Y%m%d_%H%M%S)" "$@"
