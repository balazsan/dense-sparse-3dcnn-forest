# TorchSparse Installation on CSC Roihu

**Hardware**: NVIDIA GH200 Grace Hopper (aarch64, compute capability 9.0)  
**Tested**: July 2026 — python-pytorch/2.10, CUDA 12.9.1, TorchSparse 2.1.0

---

## Step 0 — Request an interactive GPU node

Log in via the GPU login node (`roihu-gpu.csc.fi`), then request an interactive compute node:

```bash
srun --account=project_XXXXXXX --partition=gpuinteractive --gres=gpu:gh200:1 \
     --cpus-per-task=8 --mem=32768 --time=01:00:00 --pty bash
```

---

## Step 1 — Load modules

> **Note**: `cuda/12.9.1` must be loaded explicitly — it is NOT auto-loaded by `python-pytorch/2.10` on compute nodes.  
> **Important**: Run `module purge` first to avoid the system Python 3.9 contaminating the venv.

```bash
module purge
module load gcc/14.3.0 cuda/12.9.1 python-pytorch/2.10
module list   # verify modules are loaded

which nvcc
echo "CUDA_HOME=$CUDA_HOME"   # should be non-empty
```

---

## Step 2 — Create and activate a virtual environment

```bash
cd /projappl/project_XXXXXXX
python3 -m venv --system-site-packages sparse3d
source sparse3d/bin/activate
python3 --version   # verify 3.12, not 3.9
```

---

## Step 3 — Install sparsehash headers

TorchSparse requires `google/dense_hash_map` from the sparsehash library. Since `libsparsehash-dev` is not available system-wide on Roihu, install the headers into the venv manually:

```bash
cd /tmp
git clone https://github.com/sparsehash/sparsehash.git
cd sparsehash
./configure --prefix=/projappl/project_XXXXXXX/sparse3d
make install

# Verify headers are in place:
ls /projappl/project_XXXXXXX/sparse3d/include/google/
# Should show: dense_hash_map  dense_hash_set  sparse_hash_map  sparse_hash_set  ...
```

---

## Step 4 — Set build environment variables

```bash
export MAX_JOBS=8
export TORCH_CUDA_ARCH_LIST="9.0"   # GH200 Grace Hopper
export NINJA_FLAGS="-j 8"
export FORCE_CUDA=1
echo "Using CUDA_HOME=$CUDA_HOME"   # should be non-empty
```

---

## Step 5 — Install TorchSparse from source

```bash
cd /projappl/project_XXXXXXX
pip install -v --no-binary=torchsparse --no-deps --force-reinstall \
    git+https://github.com/mit-han-lab/torchsparse.git 2>&1 | tee install_log.txt

# Install additional required packages:
pip install rootpath backports.cached_property laspy
```

---

## Step 6 — Sanity test

```bash
python - <<'PY'
import torch, torchsparse
print("CUDA available:", torch.cuda.is_available())
print("Backend symbols:", [s for s in dir(torchsparse.backend) if s.endswith('_cuda')][:10], '...')
print("Has kmap downsample symbol:",
      hasattr(torchsparse.backend, 'build_kernel_map_downsample_hashmap'))
PY
```

Expected output:
```
CUDA available: True
Backend symbols: ['conv_backward_gather_scatter_cuda', ...] ...
Has kmap downsample symbol: True
```

---

## Notes for batch jobs

In your Slurm batch script, load modules and activate the venv before running:

```bash
module load gcc/14.3.0 cuda/12.9.1 python-pytorch/2.10
source /projappl/project_XXXXXXX/sparse3d/bin/activate
```

| Setting | Value |
|---------|-------|
| GPU type (`--gres`) | `gh200` |
| Partition | `gpusmall` or `gpumedium` |
| `TORCH_CUDA_ARCH_LIST` | `"9.0"` |
| Recommended `--cpus-per-task` | 32 (quarter node) |
