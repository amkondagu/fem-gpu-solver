#!/usr/bin/env bash
set -euo pipefail
output=${1:?Usage: bash scripts/data/generate_validation_matrix.sh OUTPUT [SIDE]}
side=${2:-17}
[[ $side =~ ^[1-9][0-9]*$ ]] || { echo 'SIDE must be positive' >&2; exit 1; }
mkdir -p -- "$(dirname -- "$output")"
awk -v side="$side" 'BEGIN {
  n=side*side;
  print "%%MatrixMarket matrix coordinate real symmetric";
  print n, n, n+2*side*(side-1);
  for (row=0;row<side;row++) for (col=0;col<side;col++) {
    i=row*side+col+1;
    print i,i,4;
    if (row>0) print i,i-side,-1;
    if (col>0) print i,i-1,-1;
  }
}' > "$output"
