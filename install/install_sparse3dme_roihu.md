# sparse3dme Container Installation Guide for Roihu

Complete guide for building and using the `sparse3dme` Apptainer container on
Roihu (GH200, aarch64, CUDA 12.9). The container provides:

- Python 3.10
- PyTorch 2.8.0 + CUDA 12.9
- MinkowskiEngine 0.5.4 (CUDA 12+ compatible fork)
- TorchSparse 2.1.0

Used for `--mode minkowski`, `--mode minkowski_pc`, and `--mode kpconv` in
`train.py`. Dense/sparse/sparset modes continue to use the existing `sparse3d`
venv with the system PyTorch module.

---

## Prerequisites

- Active allocation for all resource types in MyCSC (compute + storage BUs)
- Apptainer available on Roihu login nodes (`apptainer --version`)
- The `sparse3dme.def` definition file (contents at end of this document)

---

## Step 1 — Upload the definition file

Copy `sparse3dme.def` to Roihu:

```bash
scp sparse3dme.def balazsan@roihu-gpu.csc.fi:/projappl/project_XXXXXXX/
```

---

## Step 2 — Build the container

Run on the **GPU login node** (not inside an srun job):

```bash
cd /projappl/project_XXXXXXX
apptainer build --fakeroot sparse3dme.sif sparse3dme.def
```

Build takes 30-60 minutes. Expected warnings during build (all harmless):

- `openssh-client` dpkg error - fakeroot limitation, no effect on container
- `setup.py install is deprecated` - style warning from TorchSparse
- `numpy.distutils is deprecated` - warning from older build scripts
- `torchsparse 2.1.0 requires torchvision` - torchvision not needed

The build succeeds when you see `Now writing sif file.`

---

## Step 3 — Verify the container (GPU compute node required)

```bash
srun --account=project_XXXXXXX --partition=gputest \
     --gres=gpu:gh200:1 --cpus-per-task=4 --mem=8G \
     --time=00:15:00 --pty bash

apptainer exec --nv \
    --bind /scratch/project_XXXXXXX,/appl \
    /projappl/project_XXXXXXX/sparse3dme.sif \
    python3 -c "
import torch, torchsparse, MinkowskiEngine
print('Torch:       ', torch.__version__)
print('TorchSparse: ', torchsparse.__version__)
print('ME:          ', MinkowskiEngine.__version__)
print('CUDA:        ', torch.cuda.is_available())
"
```

Expected output:
```
Torch:        2.8.0+cu129
TorchSparse:  2.1.0
ME:           0.5.4
CUDA:         True
```

---

## Step 4 — Compile KPConv C++ wrappers (for --mode kpconv only)

Run inside the container using the container's own gcc (CC/CXX must be set -
the host gcc from /appl is not visible to Python inside the container):

```bash
apptainer exec --bind /scratch/project_XXXXXXX,/appl \
    /projappl/project_XXXXXXX/sparse3dme.sif \
    bash -c "cd /scratch/project_XXXXXXX/CNN/sparseIV3/models/KPConv/cpp_wrappers/cpp_subsampling && \
    CC=/usr/bin/gcc CXX=/usr/bin/g++ python3 setup.py build_ext --inplace"

apptainer exec --bind /scratch/project_XXXXXXX,/appl \
    /projappl/project_XXXXXXX/sparse3dme.sif \
    bash -c "cd /scratch/project_XXXXXXX/CNN/sparseIV3/models/KPConv/cpp_wrappers/cpp_neighbors && \
    CC=/usr/bin/gcc CXX=/usr/bin/g++ python3 setup.py build_ext --inplace"
```

The compiled .so files are written to the scratch filesystem alongside the
source files and are automatically found by kpconv_forest.py at runtime.

Verify:
```bash
apptainer exec --bind /scratch/project_XXXXXXX,/appl \
    /projappl/project_XXXXXXX/sparse3dme.sif \
    python3 -c "
import sys
sys.path.insert(0, '/scratch/project_XXXXXXX/CNN/sparseIV3/models/KPConv/cpp_wrappers/cpp_subsampling')
import grid_subsampling
print('KPConv subsampling: OK')
"
```

---

## Step 5 — Using the container in sbatch scripts

Replace the module load + venv activate lines with apptainer exec:

```bash
#!/bin/bash
#SBATCH --account=project_XXXXXXX
#SBATCH --partition=gpumedium
#SBATCH --time=05:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=8G
#SBATCH --gres=gpu:gh200:1
#SBATCH --array=1-10

SIF=/projappl/project_XXXXXXX/sparse3dme.sif

echo "== Node: $(hostname)"
echo "== Array task: ${SLURM_ARRAY_TASK_ID}"

apptainer exec --nv \
    --env OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} \
    --bind /scratch/project_XXXXXXX,/appl \
    ${SIF} python3 train.py \
    --mode minkowski \
    --voxel_size 0.30 \
    --train_csv input_data/field_data/M.csv \
    --test_csv  input_data/field_data/A.csv \
    --job_id    ${SLURM_ARRAY_JOB_ID} \
    --array_id  ${SLURM_ARRAY_TASK_ID} \
    --bs 16 --binvox --aug --lrs --patience_lr 5

mv *${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out.txt \
   runs/*_${SLURM_ARRAY_JOB_ID}/out/
```

For --mode kpconv use --cpus-per-task=32 to give 31 DataLoader workers
for the CPU-intensive neighbourhood search in the collate function.

---

## Container definition file (sparse3dme.def)

```singularity
Bootstrap: docker
From: nvidia/cuda:12.9.0-devel-ubuntu22.04

%post
    export DEBIAN_FRONTEND=noninteractive
    apt-get update
    apt-get install -y python3.10 python3-pip python3.10-dev \
        libopenblas-dev git wget || true
    dpkg --configure -a --force-confdef || true

    update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1

    python3 --version
    nvcc --version

    # PyTorch 2.8.0 with CUDA 12.9
    pip3 install torch==2.8.0+cu129 \
        --index-url https://download.pytorch.org/whl/cu129

    pip3 install setuptools==69.5.1 numpy==1.26.4

    # MinkowskiEngine (CUDA 12+ fork)
    rm -rf /tmp/MinkowskiEngineCuda13
    cd /tmp
    git clone https://github.com/AzharSindhi/MinkowskiEngineCuda13.git
    cd MinkowskiEngineCuda13
    export CUDA_HOME=/usr/local/cuda
    export TORCH_CUDA_ARCH_LIST="9.0"
    # force CUDA build even without GPU at build time
    python3 setup.py install --force_cuda --blas=openblas
    cd /tmp
    rm -rf MinkowskiEngineCuda13

    # sparsehash required by TorchSparse
    apt-get install -y libsparsehash-dev || true
    dpkg --configure -a --force-confdef || true

    # TorchSparse
    export TORCH_CUDA_ARCH_LIST="9.0"
    export FORCE_CUDA=1
    pip3 install -v --no-binary=torchsparse \
        --no-deps --no-build-isolation \
        git+https://github.com/mit-han-lab/torchsparse.git

    pip3 install tqdm backports.cached-property rootpath \
        pandas scikit-learn laspy

%environment
    export CUDA_HOME=/usr/local/cuda
    export TORCH_CUDA_ARCH_LIST="9.0"
    export PATH=/usr/local/cuda/bin:$PATH
    export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

%labels
    Author balazsan
    Description CUDA 12.9 + Python 3.10 + PyTorch 2.8.0 + ME 0.5.4 + TorchSparse 2.1.0

%test
    # GPU test must be run manually on a compute node with --nv flag:
    # apptainer exec --nv sparse3dme.sif python3 -c \
    #   "import torch, torchsparse, MinkowskiEngine; \
    #    print(torch.__version__, torchsparse.__version__, MinkowskiEngine.__version__)"
    python3 -c "import MinkowskiEngine; print('ME:', MinkowskiEngine.__version__)"
```

---

## Notes

- The container is built on the Roihu GPU login node using --fakeroot.
- TORCH_CUDA_ARCH_LIST="9.0" targets the GH200 Hopper architecture (sm_90).
- numpy==1.26.4 is pinned — ME 0.5.4 is incompatible with NumPy 2.x.
- The openssh-client dpkg error during build is a known fakeroot limitation
  and does not affect the container's functionality.
- Python's os.path.exists() cannot see files on /appl from within Python
  processes on Roihu, which is why ME cannot be installed into a venv directly.
  The container provides its own filesystem where CUDA paths are visible.
- If the container needs to be rebuilt, delete the .sif file and rerun
  apptainer build --fakeroot.
- Storage BUs must be allocated in MyCSC before job submission works —
  even compute jobs are blocked if the storage allocation is missing.
