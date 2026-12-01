#!/usr/bin/env bash
# Submit from the repository root: sbatch -A YOUR_ACCOUNT scripts/slurm/validation.slurm
#SBATCH -J fem_validation
#SBATCH -o fem-validation.%j.out
#SBATCH -e fem-validation.%j.err
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH -t 02:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load gcc/11.2.0 cuda/12.2 python3/3.9.7 llvm/18.1.7
result="results/validation-${SLURM_JOB_ID}"
python3 scripts/fetch_inputs.py --generated
bash scripts/validate_ls6.sh all "$result"
python3 scripts/summarize_validation.py "$result"
