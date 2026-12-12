#!/bin/bash -l
#SBATCH --job-name=lesion-chk
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=a40:1
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --chdir=/project2/ruishanl_1185/zechuanl/mri
#SBATCH --output=/project2/ruishanl_1185/zechuanl/mri/logs/lesion-chk-%j.log

set -e
module load conda
eval "$(conda shell.bash hook)"
conda activate /project2/ruishanl_1185/zechuanl/mri/envs/mri312

export HF_HOME=/scratch1/zechuanl/hf_cache
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1

srun /project2/ruishanl_1185/zechuanl/mri/envs/mri312/bin/python src/check_lesion_baseline.py
