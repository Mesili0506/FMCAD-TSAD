#!/usr/bin/env bash
set -euo pipefail

dataset="$1"
shift
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

exec "${PYTHON:-python}" "$root/run.py" train --dataset "$dataset" \
    --data-root "$root/dataset" --spot-script "$root/spot.py" \
    --output "$root/runs/$dataset" "$@"
