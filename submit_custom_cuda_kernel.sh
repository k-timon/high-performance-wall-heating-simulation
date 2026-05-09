#!/bin/sh
#BSUB -q c02613
#BSUB -J custom_cuda_kernel
#BSUB -n 4  
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=2GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 00:05
#BSUB -o output/custom_cuda_kernel_%J.out
#BSUB -e output/custom_cuda_kernel_%J.err

source /dtu/projects/02613_2025/conda/conda_init.sh
conda activate 02613_2026

nvidia-smi
python -u src/simulate_custom_cuda_kernel.py 10