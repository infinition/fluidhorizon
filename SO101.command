#!/bin/zsh
cd "${0:A:h}"
export FH_LANG=fr
exec .venv/bin/mjpython -m fluidhorizon.view "$@"
