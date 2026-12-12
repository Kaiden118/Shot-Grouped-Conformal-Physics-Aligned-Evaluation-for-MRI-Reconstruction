#!/bin/bash -l
#SBATCH --job-name=plan-a-full
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=a40:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --chdir=/project2/ruishanl_1185/zechuanl/mri
#SBATCH --output=/project2/ruishanl_1185/zechuanl/mri/logs/plan-a-full-%j.log

set -e
module load conda
eval "$(conda shell.bash hook)"
conda activate /project2/ruishanl_1185/zechuanl/mri/envs/mri312
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
PYTHONPATH=src srun /project2/ruishanl_1185/zechuanl/mri/envs/mri312/bin/python src/exp_plan_a_full.py --val-vols 15 --test-vols 35
