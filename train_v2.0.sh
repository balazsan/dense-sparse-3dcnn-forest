#!/bin/bash
# author: balazsan
# Dense network matched to Sparse (train_v2.0.py --mode dense_match), Roihu.
#
# Usage (direction from the command line, nothing to edit in the file):
#   test job, one run, Mikkeli -> Aanekoski:
#       sbatch --array=1-1 -J DvsDM_trainM_30cm train_v2.0.sh M A
#   full set, ten runs per direction:
#       sbatch --array=1-10 -J DvsDM_trainM_30cm train_v2.0.sh M A
#       sbatch --array=1-10 -J DvsDM_trainA_30cm train_v2.0.sh A M
#   short test in the gputest partition (15 min max), 10 epochs only:
#       sbatch --partition=gputest --time=00:15:00 --array=1-1 -J DvsDM_test train_v2.0.sh M A --epochs 10 --val_freq 5
#   selftest of the window placement against the TorchSparse in this venv:
#       sbatch --array=1-1 -J DvsDM_selftest --export=ALL,SELFTEST=1 train_v2.0.sh M A
#
# Time limit: the matched network needs about 4.5 times the compute of the
# TF-style Dense (133 vs 29 GMAC per plot).  12 h is a guess for the test job;
# set it from the measured time per epoch and the number of epochs.
# Memory: about 70 GB of activations at batch 32 (--bs 16 plus the rotated
# copies) on a 96 GiB GH200; check peak memory in the gpumem csv file.

#SBATCH -J DvsDM_30cm
#SBATCH -o %x_%A_%a.out.txt
#SBATCH -e %x_%A_%a.err.txt
#SBATCH --account=project_2001508
#SBATCH --partition=gpumedium
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=8G
#SBATCH --gres=gpu:gh200:1
#SBATCH --array=1-1

TRAIN=${1:-M}      # training area: M or A
TEST=${2:-A}       # test area: A or M

###################
# Job environment #
###################
VENV_DIR=/projappl/project_2001508/sparse3d

module purge
module load gcc/14.3.0 cuda/12.9.1 python-pytorch/2.10
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
# less memory fragmentation, useful when the GPU memory is nearly full
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Activate venv with TorchSparse (needed for --selftest and --dryrun checks)
source "${VENV_DIR}/bin/activate"
# Diagnostics
echo "== Node: $(hostname)"
echo "== Array task: ${SLURM_ARRAY_TASK_ID}"
echo "== Train ${TRAIN}, test ${TEST}"
python -c "import torch, torchsparse; print('torch', torch.__version__, 'torchsparse', torchsparse.__version__)"

# Optional: check the window placement against this TorchSparse build and exit
if [ "${SELFTEST:-0}" = "1" ]; then
    python train_v2.0.py --selftest
    exit $?
fi

# GPU memory log (one line per minute) to read the peak afterwards
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu \
           --format=csv -l 60 > gpumem_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.csv &
SMI_PID=$!

python train_v2.0.py --mode dense_match --voxel_size 0.30 \
     --train_csv input_data/field_data/${TRAIN}.csv \
     --test_csv  input_data/field_data/${TEST}.csv \
     --job_id    ${SLURM_ARRAY_JOB_ID} \
     --array_id  ${SLURM_ARRAY_TASK_ID} \
     --bs 16 --binvox --aug --lrs --patience_lr 5 \
     "${@:3}"       # optional extra options, e.g. --epochs 10

kill ${SMI_PID} 2>/dev/null

mv *${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.txt runs/*_${SLURM_ARRAY_JOB_ID}/out
mv gpumem_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.csv runs/*_${SLURM_ARRAY_JOB_ID}/out
