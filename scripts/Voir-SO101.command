#!/bin/zsh
set -eu
cd "${0:A:h:h}"
if [[ -x .venv/bin/mjpython && -f work/change/change-70002.npz ]]; then
    exec ./SO101.command --trace work/change/change-70002.npz
fi
exec open -a FluidHorizon
