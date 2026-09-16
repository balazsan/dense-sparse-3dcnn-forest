#!/bin/bash
# author: balazsan
#SBATCH -J sparse_vs_dense_%A_%a
#SBATCH -o sparse_vs_dense_%A_%a.out.txt
#SBATCH -e sparse_vs_dense_%A_%a.err.txt
#SBATCH --account=project_XXXXXXX
#SBATCH --partition=gpumedium
#SBATCH --time=05:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=8G
#SBATCH --gres=gpu:gh200:1
#SBATCH --array=1-10

###################
# Job environment #
###################
VENV_DIR=/projappl/project_XXXXXXX/sparse3d

module purge
module load gcc/14.3.0 cuda/12.9.1 python-pytorch/2.10
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
# Activate venv with TorchSparse
source "${VENV_DIR}/bin/activate"
# Diagnostics
echo "== Node: $(hostname)"
echo "== Array task: ${SLURM_ARRAY_TASK_ID}"

# CHANGE FIRST 3 LINES!!!
python train.py --mode dense --voxel_size 0.20 \
     --train_csv input_data/field_data/M.csv \
     --test_csv  input_data/field_data/A.csv \
     --job_id    ${SLURM_ARRAY_JOB_ID} \
     --array_id  ${SLURM_ARRAY_TASK_ID} \
     --bs 8 --binvox --aug --lrs

mv *${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.txt runs/*_${SLURM_ARRAY_JOB_ID}/out