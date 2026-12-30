#!/usr/bin/env bash
# Run the Amandus RT2 cell solver once per original geometry.
set -euo pipefail
bin=$(realpath "${1:?Usage: generate_cells.sh BUILD/brinkman_hmm NEW.csv}")
dest=${2:?Missing output file}
[[ -x $bin/brinkman3_cell && -f $bin/stokes_perforated_darcy-cellproblem.prm ]]
[[ ! -e $dest ]] || { echo "Output already exists" >&2; exit 1; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp "$bin/stokes_perforated_darcy-cellproblem.prm" "$tmp/"
solve() {
    (cd "$tmp"
     rm -f case.csv
     "$bin/brinkman3_cell" "$@"
     awk -F, 'NF!=1031 {exit 1} END {if(NR!=1) exit 1}' case.csv
     cat case.csv >> cells.csv)
}
for width in 8 10 12 14 16 18 20 24; do
    if [[ $width == 16 ]]; then
        solve 16 0 1
        solve 16 1 -1
    fi
    solve "$width" 1 0
    solve "$width" 1 1
    solve "$width" 2 1
done
cp "$tmp/cells.csv" "$dest"
