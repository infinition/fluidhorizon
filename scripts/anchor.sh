#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
for seed in 17 29 43; do
    .venv/bin/python -u -m fluidhorizon.train --run "anchor$seed" --seed "$seed" --motion .2 --anchor .15 --steps 500 --batch 16 --models pde
    .venv/bin/python -u -m fluidhorizon.probes "work/anchor$seed-pde.pt"
done
