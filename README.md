# Comparing dense and sparse convolutional neural networks for predicting forest stand variables from airborne laser scanning data in boreal forests

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXXX)

This repository contains the code for the paper:

> Balazs A, Kangas A, Tuominen S, Kukkonen M, Packalen P (2026) Comparing dense and sparse convolutional neural networks for predicting forest stand variables from airborne laser scanning data in boreal forests. *Silva Fennica* (submitted).

**Version used in the paper: v2.0.0.** Release v1.0.0 contains the earlier `train.py` only and does not include the matched dense network (`dense_match`) that was used for Dense in the paper.

## Overview

Five three-dimensional convolutional neural network (CNN) variants are compared for predicting total volume of growing stock, volumes of Scots pine, Norway spruce and broadleaved species, mean height and mean diameter from airborne laser scanning (ALS) data. The data come from two study areas in southern Finland, Mikkeli (M) and Äänekoski (A). Each network is trained on one area and tested on the other.

| Variant in the paper | `--mode` | Description |
|----------------------|----------|-------------|
| Dense | `dense_match` | InceptionV3-based network with ordinary (dense) 3D convolution. It is the exact dense counterpart of Sparse: same layers, channels, kernel sizes, strides, initialization scale, normalization and training settings. Only the convolution type differs. |
| Sparse | `sparse` | The same InceptionV3-based network with sparse convolution on the occupied voxels only (TorchSparse). |
| Sparse Tuned | `sparset` | Sparse with tuned training: dropout, softplus on total volume, softmax temperature, AdamW and gradient clipping. |
| Minkowski Voxel | `minkowski` | SE-ResNet50 (Oehmcke et al. 2024) with sparse convolution on voxels computed beforehand (MinkowskiEngine). |
| Minkowski Point | `minkowski_pc` | The same SE-ResNet50, with voxels built from the laser scanning points during training. |

Other modes in the code, not used in the paper:

| `--mode` | Description |
|----------|-------------|
| `dense` | PyTorch port of the TensorFlow/Keras InceptionV3 network of Balazs et al. (2025) (TensorFlow "same" padding, maximum pooling). It is not an exact dense copy of Sparse. |
| `kpconv` | Kernel point convolution, preliminary tests only. |

`train_v2.0.py` is `train.py` plus the new `dense_match` mode and the options `--dm_init`, `--selftest` and `--dryrun`. The code of all other modes is unchanged.

## Repository structure

```
├── train_v2.0.py             # Training and evaluation script, all modes (v2.0.0, used in the paper)
├── train_v2.0.sh             # SLURM script for dense_match (CSC Roihu); adapt the account and paths
├── train.py                  # Earlier script from v1.0.0 (kept for reference)
├── train_roihu.sh            # SLURM script used with train.py
├── models/
│   ├── oehmcke_minkowski.py  # SE-ResNet50 backbone (adapted from Oehmcke et al. 2024)
│   └── me_pointcloud.py      # Minkowski Point dataset and model
├── voxelize.py               # Voxelization of the ALS point clouds
├── significance_test.py      # Significance tests between the variants
├── summarize_runs.py         # Summary of the ten runs of a variant
├── las_density_stats.py      # Point density statistics
└── install/                  # Installation notes for TorchSparse and MinkowskiEngine on Roihu
```

## Requirements

The paper results were obtained on CSC Roihu (NVIDIA GH200, aarch64) with:

| Software | Version |
|----------|---------|
| Python | [version] |
| PyTorch | 2.10 (CSC module `python-pytorch/2.10`) |
| CUDA | 12.9.1 |
| GCC | 14.3.0 |
| TorchSparse | 2.1.0 |
| MinkowskiEngine | [version] (only for the two Minkowski variants) |
| NumPy, pandas, scikit-learn, laspy | [versions] |

The full list of installed packages is in `requirements.txt`. The preliminary voxel size tests (Supplementary file S1 of the paper) used the TensorFlow 2.21 implementation of the network of Balazs et al. (2025). That code is not part of this repository.

Installation notes for the aarch64 machine are in `install/`. Dense, Sparse and Sparse Tuned need PyTorch and TorchSparse. The Minkowski variants additionally need MinkowskiEngine built for the target architecture.

## Data

The data are not included and cannot be redistributed by the authors.

- **Field data.** Tree-map plot measurements made by the Finnish Forest Centre in 2020. They can be requested from the Finnish Forest Centre (https://www.metsakeskus.fi/en). The sample plots used here are circular plots of 9 m radius inside the tree-map plots (1483 in M, 940 in A).
- **ALS data.** The *Laser scanning data 5 p* data set of the National Land Survey of Finland (NLS), acquired in June 2020. It can be ordered from the NLS download service (https://www.maanmittauslaitos.fi/en/laser-skanning-data/terms-of-use) for a delivery charge. Under the terms of use, point clouds with a density above 0.5 points m⁻² may not be published or distributed to third parties and may be processed only in the EU/EEA. The data must be credited as: "Contains the National Land Survey's Laser scanning data 5 p data set from 2020". All variants except Minkowski Point read voxel files made from the point clouds (`voxelize.py`). These voxel files are derived from the NLS data and are therefore not distributed either.

### Field data format

Field data are read from `input_data/field_data/A.csv` and `M.csv`. The file name's first letter identifies the area.

| Column | Description | Unit |
|--------|-------------|------|
| `kaid` | Plot ID | — |
| `v` | Total volume of growing stock (V_tot) | m³ ha⁻¹ |
| `vma` | Volume of Scots pine (V_pine) | m³ ha⁻¹ |
| `vku` | Volume of Norway spruce (V_spruce) | m³ ha⁻¹ |
| `vle` | Volume of broadleaved species (V_broad) | m³ ha⁻¹ |
| `h` | Mean height (H) | m |
| `d` | Mean diameter at breast height (D) | cm |
| `x` | Plot centre easting (ETRS-TM35FIN) | m |
| `y` | Plot centre northing (ETRS-TM35FIN) | m |

Height and diameter are multiplied by 10 inside the code to bring their value range closer to that of the volumes. The results are converted back before evaluation.

### Working directory layout

```
input_data/field_data/A.csv, M.csv
input_data/voxels/A_dense_30cm.npz     # voxels (N, 60, 60, 120, 1), plot_ids (N,)
input_data/voxels/A_sparse_30cm.npz    # coords, counts, offsets, plot_ids
input_data/ALS/sp/<kaid>.las           # only for minkowski_pc
(the same files for M)
```

## Usage

### Step 1: Voxelize the ALS point clouds

```bash
python voxelize.py \
    --las_dir input_data/ALS/sp \
    --out_dir input_data/voxels \
    --voxel_size 0.30 \
    --z_max 36.0
```

### Step 2: Train and test

The settings used in the paper were `--bs 16 --binvox --aug --lrs --patience_lr 5` and 30 cm voxels. The training area is given by `--train_csv` and the test area by `--test_csv`.

```bash
# Dense (matched), train on Mikkeli, test on Äänekoski
python train_v2.0.py --mode dense_match --voxel_size 0.30 \
    --train_csv input_data/field_data/M.csv \
    --test_csv  input_data/field_data/A.csv \
    --job_id 1 --array_id 1 \
    --bs 16 --binvox --aug --lrs --patience_lr 5

# Sparse, Sparse Tuned, Minkowski Voxel, Minkowski Point: change --mode to
#   sparse | sparset | minkowski | minkowski_pc
# (the Minkowski modes need MinkowskiEngine; minkowski_pc reads the LAS files in input_data/ALS)
```

`--job_id` and `--array_id` only name the output folders. For the ten runs per direction used in the paper, submit a SLURM array with `train_v2.0.sh` (it runs the `dense_match` mode; change `--mode` in the script for the other variants):

```bash
sbatch --array=1-10 -J DvsDM_trainM_30cm train_v2.0.sh M A
sbatch --array=1-10 -J DvsDM_trainA_30cm train_v2.0.sh A M
```

Before use, change the SLURM account, the module names and `VENV_DIR` in the script to match your system.

Checks that need no data:

```bash
python train_v2.0.py --dryrun [--bs 1] [--dryrun_device cuda]   # shapes of the dense matched network
python train_v2.0.py --selftest                                  # window placement and initialization against TorchSparse (needs a GPU)
```

Evaluation only, from a saved checkpoint:

```bash
python train_v2.0.py --mode dense_match --voxel_size 0.30 \
    --train_csv input_data/field_data/M.csv --test_csv input_data/field_data/A.csv \
    --job_id 1 --array_id 1 --best_path Model_chp_1_1/best_ep000085.pt --only_eval --binvox
```

### Outputs

```
runs/<mode>_train<X>_<cm>cm_<jobid>/
    logs/        training and validation logs of each run
    predictions/ test_predictions_<arrayid>.csv, test_metrics_<arrayid>.csv
    out/         SLURM output and GPU memory log
Model_chp_<jobid>_<arrayid>/   best model weights
```

### Step 3: Summarize and test

```bash
python summarize_runs.py --run_dir runs --prefix <run folder prefix>
python significance_test.py
```

Edit the `DIRECTIONS` dictionary in `significance_test.py` to point to your run directories.

## Computational cost

Measured on one NVIDIA GH200 GPU with ten processor cores (Table 6 of the paper). The time per epoch is for training on M, and the peak memory is the highest value reported by `nvidia-smi`.

| Variant | Time per epoch (s) | Peak GPU memory (GB) | Time per run, M → A / A → M (min) |
|---------|-------------------:|---------------------:|----------------------------------:|
| Dense | 48.6 | 73.8 | 182 / 110 |
| Sparse | 9.6 | 14.0 | 27 / 23 |
| Sparse Tuned | 9.6 | 13.6 | 42 / 30 |
| Minkowski Voxel | 11.0 | 6.2 | 41 / 24 |
| Minkowski Point | 11.8 | 6.3 | 52 / 27 |

Dense needs a GPU with about 80 GB of memory at batch size 16. A smaller `--bs` fits smaller GPUs but changes the training and therefore the results.

## Citation

If you use this code, please cite the paper and the archived code:

```bibtex
@article{balazs2026dense,
  title   = {Comparing dense and sparse convolutional neural networks for predicting
             forest stand variables from airborne laser scanning data in boreal forests},
  author  = {Balazs, Andras and Kangas, Annika and Tuominen, Sakari and
             Kukkonen, Mikko and Packalen, Petteri},
  journal = {Silva Fennica},
  year    = {2026},
  note    = {Submitted}
}

@misc{balazs2026code,
  title        = {Code for comparing dense and sparse convolutional neural networks for
                  predicting forest stand variables from airborne laser scanning data},
  author       = {Balazs, Andras and Kangas, Annika and Tuominen, Sakari and
                  Kukkonen, Mikko and Packalen, Petteri},
  year         = {2026},
  howpublished = {Zenodo [Software]},
  doi          = {10.5281/zenodo.XXXXXXXX}
}
```

## Acknowledgements

The SE-ResNet50 backbone (`models/oehmcke_minkowski.py`) is adapted from:

> Oehmcke S, Li L, Trepekli K, Revenga JC, Nord-Larsen T, Gieseke F, Igel C (2024) Deep point cloud regression for above-ground forest biomass estimation from airborne LiDAR. *Remote Sensing of Environment* 302, article id 113968. https://doi.org/10.1016/j.rse.2023.113968

Computational resources were provided by CSC – IT Center for Science, Finland.

This work was supported by the Research Council of Finland Flagship Programme for the Forest-Human-Machine Interplay—Building Resilience, Redefining Value Networks and Enabling Meaningful Experiences (UNITE) (decision number 359174), and the project Asynchronous datasets in large-area forest inventories by remote sensing (ASYNC) (decision number 355267).

## Licence

This code is released under the MIT licence (see `LICENSE`).
