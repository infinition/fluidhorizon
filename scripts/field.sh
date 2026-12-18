#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
rev=3327721701265cc257187884179283bd16343ac1
src="${1:-$HOME/Coding/nexearch/solutions/ml/FluidWorld}"
mkdir -p work/field
if git -C "$src" cat-file -e "$rev^{commit}" 2>/dev/null; then
    git -C "$src" archive "$rev" fluidworld LICENSE > work/field.tar
    tar -xf work/field.tar -C work/field
else
    curl -fsSL "https://codeload.github.com/infinition/FluidWorld/tar.gz/$rev" -o work/field.tar.gz
    tar -xzf work/field.tar.gz -C work/field --strip-components=1 "FluidWorld-$rev/fluidworld" "FluidWorld-$rev/LICENSE"
fi
