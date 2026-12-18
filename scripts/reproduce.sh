#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
py=.venv/bin/python
"$py" -m fluidhorizon.collect
"$py" -m fluidhorizon.train --steps 500 --batch 16 --models pde nodiff vit full v1
"$py" -m fluidhorizon.probes work/pilot-*.pt
for seed in 17 29 43; do
    suffix=$seed
    if [[ "$seed" == 17 ]]; then
        suffix=''
    else
        "$py" -m fluidhorizon.train --run "pilot$seed" --seed "$seed" --steps 500 --batch 16 --models pde
        "$py" -m fluidhorizon.probes "work/pilot$seed-pde.pt"
    fi
    "$py" -m fluidhorizon.train --run "motion$suffix" --seed "$seed" --motion .2 --steps 500 --batch 16 --models pde nodiff vit
    "$py" -m fluidhorizon.probes work/motion"$suffix"-*.pt
done
"$py" -m fluidhorizon.forks work/pilot-*.pt work/motion-*.pt
"$py" -m fluidhorizon.shortcut work/pilot-*.pt work/motion-*.pt
control=("$py" -m fluidhorizon.control)
opts=(--rounds 2 --limit 60)
"${control[@]}" work/pilot-*.pt --tasks reach --noise clean black noise occlusion --episodes 2 --modes short "${opts[@]}" --out work/stress
"${control[@]}" work/motion-pde.pt --modes short fixed adaptive randomsplit flat --episodes 4 --tasks detour reach "${opts[@]}" --out work/hierarchy
"${control[@]}" work/motion-{pde,nodiff,vit}.pt --tasks reach --episodes 16 --modes short --seed 21000 "${opts[@]}" --out work/confirm
"$py" -m fluidhorizon.imitation
"$py" -m fluidhorizon.collect --manipulation --offset 1080 --count 40
"$py" -m fluidhorizon.train --run cube --motion .2 --episodes 40 --offset 1080 --init work/motion-pde.pt --batch 16 --steps 300 --models pde
"${control[@]}" work/cube-pde.pt --tasks place push --modes short adaptive --episodes 4 --limit 160 --rounds 2 --seed 41000 --out work/cube-control
"$py" -m fluidhorizon.options work/cube-pde.pt work/motion-pde.pt
"$py" -m fluidhorizon.mirror work/cube-pde.pt
"$py" -m fluidhorizon.change work/cube-pde.pt
"$py" -m fluidhorizon.reflex work/cube-pde.pt
"$py" -m fluidhorizon.settle
"$py" -m fluidhorizon.crossed
"$py" scripts/report.py
