#!/usr/bin/env bash
# Compatibility entry point. The maximal historical sweep is under scripts/archive/.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
exec bash scripts/benchmark/run_final.sh "$@"
