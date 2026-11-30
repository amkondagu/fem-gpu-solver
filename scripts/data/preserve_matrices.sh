#!/usr/bin/env bash
# Run BEFORE updating an existing checkout that still tracks matrices.
# This creates and verifies an external copy. It never removes the source.
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
destination=${1:?Usage: bash scripts/data/preserve_matrices.sh /absolute/external/backup-directory}
destination=$(realpath -m "$destination")
case "$destination/" in "$repo/"*) echo 'Backup must be outside the repository' >&2; exit 1;; esac
[[ ! -e "$destination" ]] || { echo 'Backup destination already exists' >&2; exit 1; }
[[ -d "$repo/matrices" ]] || { echo 'No matrices directory' >&2; exit 1; }
mkdir -p "$destination"
cp -a "$repo/matrices" "$destination/matrices"
(cd "$repo" && find matrices -type f -print0 | sort -z | xargs -0 -r sha256sum) > "$destination/input_hashes.txt"
(cd "$destination" && sha256sum --check input_hashes.txt)
printf 'Verified backup: %s\nAfter updating Git, restore with:\ncp -an -- %q/matrices/. %q/matrices/\n' "$destination" "$destination" "$repo"
