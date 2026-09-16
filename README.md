# Architecture Matters: Dense and Sparse 3D CNNs for ALS-Based Forest Inventory in the Boreal Zone
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22788816.svg)](https://doi.org/10.5281/zenodo.22788816)

This repository contains the code for the paper:

> Balazs A, Kangas A, Tuominen S, Kukkonen M, Packalen P (2025) Architecture Matters: Dense and Sparse 3D Convolutional Neural Networks for Airborne Laser Scanning-Based Forest Inventory in the Boreal Zone. *Silva Fennica*.

## Overview

Five 3D-CNN variants are compared for growing stock volume and forest stand variable estimation from airborne laser scanning (ALS) data, using two Finnish boreal forest study areas (Mikkeli and Äänekoski):

| Mode | Description |
|------|-------------|
| `dense` | Dense InceptionV3-based 3D-CNN (PyTorch) |
| `sparse` | Sparse InceptionV3 (TorchSparse) |
| `sparset` | Sparse InceptionV3 Tuned (TorchSparse + AdamW, dropout, softplus, temperature) |
| `minkowski` | SE-ResNet50 on voxelized input (MinkowskiEngine) |
| `minkowski_pc` | SE-ResNet50 on raw LAS point clouds (MinkowskiEngine) |

## Repository structure

```
├── train.py                  # Main training script (all 5 modes)
├── oehmcke_minkowski.py      # ME SE-ResNet50 backbone (Oehmcke et al. 2024)
├── me_pointcloud.py          # ME PC dataset and model
├── voxelize.py               # ALS point cloud voxelization pipeline
├── significance_test.py      # Statistical significance testing (Shapiro-Wilk + t/MW)
├── summarize_runs.py         # Aggregate results across 10 runs
├── las_density_stats.py      # Point density statistics
├── train_roihu.sh            # Example SLURM submission script (CSC Roihu)
├── install/
│   ├── install_sparse3dme_roihu.md   # MinkowskiEngine installation on Roihu (aarch64)
│   └── install_torchsparse_roihu.txt # TorchSparse installation on Roihu
├── field_data/               # Field data CSVs (not included — see Data availability)
│   ├── A.csv                 # Äänekoski plots
│   └── M.csv                 # Mikkeli plots
└── voxels/                   # Pre-voxelized ALS data (not included — see Data availability)
    ├── A/
    └── M/
```

## Requirements

### Dense and Sparse variants (TorchSparse)

```
python >= 3.10
torch >= 2.0
torchsparse >= 2.1
numpy
pandas
scikit-learn
laspy
tqdm
```

See `install_torchsparse_roihu.txt` for installation on CSC Roihu (GH200, aarch64).

### ME Vox and ME PC variants (MinkowskiEngine)

```
python >= 3.10
torch >= 2.10
MinkowskiEngine >= 0.5.4
numpy
pandas
scikit-learn
laspy
tqdm
```

See `install_sparse3dme_roihu.md` for installation on CSC Roihu (GH200, aarch64).

## Data

Field reference data were collected by the Finnish Forest Centre (SMK) in 2020. ALS data were acquired by the National Land Survey of Finland (NLS) as part of the national laser scanning programme.

- **ALS data**: Available for research use from the NLS upon application: https://www.maanmittauslaitos.fi/en
- **Field data**: Available on request from the Finnish Forest Centre (SMK): https://www.metsakeskus.fi/en

### Field data format

The field data CSV files should contain the following columns:

| Column | Description | Unit |
|--------|-------------|------|
| `kaid` | Plot ID | — |
| `v` | Total growing stock volume (V_tot) | m³ ha⁻¹ |
| `vma` | Pine volume (V_pine) | m³ ha⁻¹ |
| `vku` | Spruce volume (V_spruce) | m³ ha⁻¹ |
| `vle` | Broad-leaved volume (V_broad) | m³ ha⁻¹ |
| `h` | Mean stand height (H) | m |
| `d` | Mean stem diameter (D) | cm |
| `x` | Plot centre easting (ETRS-TM35FIN) | m |
| `y` | Plot centre northing (ETRS-TM35FIN) | m |

Height (H) and diameter (D) are multiplied by 10 internally to approximately match the value range of volume variables.

## Usage

### Step 1: Voxelize ALS point clouds

```bash
python voxelize.py \
    --las_dir ALS/sp \
    --out_dir voxels \
    --voxel_size 0.30 \
    --z_max 36.0
```

### Step 2: Train a model

```bash
# Dense InceptionV3, train on Äänekoski, test on Mikkeli
python train.py \
    --mode dense \
    --train_csv field_data/A.csv \
    --test_csv field_data/M.csv \
    --voxel_dir voxels \
    --run_id A2M_dense \
    --epochs 2000

# ME Vox, train on Mikkeli, test on Äänekoski
python train.py \
    --mode minkowski \
    --train_csv field_data/M.csv \
    --test_csv field_data/A.csv \
    --voxel_dir voxels \
    --run_id M2A_mevox \
    --epochs 2000

# ME PC (raw point clouds), train on Mikkeli, test on Äänekoski
python train.py \
    --mode minkowski_pc \
    --train_csv field_data/M.csv \
    --test_csv field_data/A.csv \
    --las_dir ALS/sp \
    --run_id M2A_mepc \
    --epochs 2000
```

For 10 independent runs (as in the paper), repeat with different `--run_id` suffixes or use the SLURM array script `train_roihu.sh`.

### Step 3: Summarize results

```bash
python summarize_runs.py --run_dir runs --prefix A2M_dense
```

### Step 4: Significance testing

```bash
python significance_test.py
```

Edit the `DIRECTIONS` dictionary in `significance_test.py` to point to your run directories.

## Hardware

Experiments were conducted on the CSC Roihu HPC cluster (NVIDIA GH200 GPUs, aarch64). The Dense and Sparse variants can also run on x86_64 hardware with a standard PyTorch + TorchSparse installation. The ME variants require MinkowskiEngine compiled for the target architecture.

Approximate training time per run (one GPU):
- Dense: ~1 h
- Sparse / Sparse Tuned: ~20-50 min
- ME Vox / ME PC: ~30-40 min

## Citation

```bibtex
@article{balazs2025architecture,
  title={Architecture Matters: Dense and Sparse 3D Convolutional Neural Networks
         for Airborne Laser Scanning-Based Forest Inventory in the Boreal Zone},
  author={Balazs, Andras and Kangas, Annika and Tuominen, Sakari and
          Kukkonen, Mikko and Packalen, Petteri},
  journal={Silva Fennica},
  year={2026}
}
```

## Acknowledgements

The SE-ResNet50 backbone (`oehmcke_minkowski.py`) is adapted from:

> Oehmcke S, Li L, Trepekli K, Revenga JC, Nord-Larsen T, Gieseke F, Igel C (2024)
> Deep point cloud regression for above-ground forest biomass estimation from airborne LiDAR.
> *Remote Sensing of Environment*, 302, 113968.
> https://doi.org/10.1016/j.rse.2023.113968

Computational resources were provided by CSC — IT Center for Science, Finland.

This work was supported by the Research Council of Finland flagship projects UNITE
(decision number 359174) and ASYNC (decision number 355267).

## Licence

This code is released under the [Creative Commons Attribution-ShareAlike 4.0 International licence](LICENSE).
