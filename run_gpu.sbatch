#!/bin/bash -l
#SBATCH --job-name=vlm-phys
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=a40:1
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --chdir=/project2/ruishanl_1185/zechuanl/mri
#SBATCH --output=/project2/ruishanl_1185/zechuanl/mri/logs/vlm-phys-%j.log

set -e
module load conda
eval "$(conda shell.bash hook)"
conda activate /project2/ruishanl_1185/zechuanl/mri/envs/mri312

export HF_HOME=/scratch1/zechuanl/hf_cache
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4

PY=/project2/ruishanl_1185/zechuanl/mri/envs/mri312/bin/python

# 先跑我们的核心方法（同时生成并缓存好标准的 train/test 数据集）
srun $PY src/exp_vlm_physics_align.py --mode physics_lora --epochs 3

# 紧接着在完全同一份缓存数据上跑“纯图像 LoRA”对照组
srun $PY src/exp_vlm_physics_align.py --mode image_lora --epochs 3

# 再跑“MMRQA 图像统计文本注入 + LoRA”对照组
srun $PY src/exp_vlm_physics_align.py --mode mmrqa_text_lora --epochs 3