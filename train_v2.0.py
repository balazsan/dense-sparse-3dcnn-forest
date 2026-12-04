#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_v2.0.py  -  Dense, Sparse and Minkowski 3D-CNNs for predicting forest
stand variables (growing stock volume, mean height, mean diameter and species
volumes) from voxelized airborne laser scanning data.

Version 2.0 = train.py + one new mode, ``dense_match``.  The code of all
existing modes is unchanged, so earlier results remain reproducible.  The
only other changes are the corrected documentation below, the options
--dm_init, --selftest and --dryrun, and the helper DENSE_MODES.

MODES
-----
dense        DenseIV3: PyTorch port of the TensorFlow/Keras network of
             Balazs et al. (2025).  TF 'same' padding, maximum pooling, ReLU
             in the stem, truncated-normal initialisation, BatchNorm momentum
             0.01.  Input: dense voxel arrays.
sparse       SparseIV3 (TorchSparse).  NOT an exact copy of ``dense``:
               - no maximum pooling (pool3, pool5, pooling branches of the
                 Inception modules); the pooling branches of the reductions
                 are stride-2 convolutions and the others are 1x1 convolutions;
               - the feature maps stay at 30 x 30 x 60 through the first three
                 Inception modules (DenseIV3: 15 x 15 x 29);
               - InceptionLayer2 / ReductionB use kernels of size 3 along each
                 axis (DenseIV3: kernels spanning the whole X, Y and Z/2);
               - ELU in the stem (DenseIV3: ReLU);
               - Kaiming-normal initialisation without bias, BatchNorm
                 momentum 0.1 (DenseIV3: truncated normal, bias 0.1, 0.01);
               - global average over occupied voxels only.
sparset      SparseIV3Tuned: sparse + dropout 0.3, softplus on V_tot, softmax
             temperature 1.5, AdamW (weight decay 1e-4), gradient clipping 1.0.
dense_match  DenseMatchedIV3 (new): the exact dense-convolution counterpart of
             ``sparse``.  Same layers, channels, kernel sizes, strides,
             activation, initialisation scale and BatchNorm settings, and the
             same window placement as TorchSparse; only the convolution type
             differs (see the DENSE-MATCHED MODEL section).  Input: the same
             dense voxel arrays as ``dense``.
minkowski    Oehmcke et al. (2024) SE-ResNet50 (MinkowskiEngine) on the
             pre-voxelized sparse arrays.
minkowski_pc Same network on voxels built at run time from the LAS points.
kpconv       Kernel point convolution (preliminary tests only).

Use ``dense_match`` with the same training settings as ``sparse`` (e.g.
--patience_lr 5) for the comparison of dense and sparse convolution, and
``dense`` for the replication of the TensorFlow network.

OUTPUT HEADS (all modes)
    V_tot, H, D : Dense(1) each (H and D are scaled x10 during training)
    V_pine, V_spruce, V_decid : softmax proportions x V_tot
Loss: plain MSE across all six outputs and all samples of a batch.

tau: softmax temperature for the species proportions (logits / tau).  tau > 1
     gives softer proportions.  Applies to DenseIV3, DenseMatchedIV3 and
     SparseIV3; SparseIV3Tuned uses a fixed tau = 1.5.

USAGE EXAMPLES
    # dense convolution, same layers as sparse (new)
    python train_v2.0.py --mode dense_match --voxel_size 0.30 \\
        --train_csv input_data/field_data/M.csv \\
        --test_csv  input_data/field_data/A.csv \\
        --job_id ${SLURM_ARRAY_JOB_ID} --array_id ${SLURM_ARRAY_TASK_ID} \\
        --bs 16 --binvox --aug --lrs --patience_lr 5

    # TF-style dense network
    python train_v2.0.py --mode dense --voxel_size 0.30 \\
        --train_csv input_data/field_data/M.csv \\
        --test_csv  input_data/field_data/A.csv \\
        --bs 16 --binvox --aug --lrs --patience_lr 3

    # sparse network
    python train_v2.0.py --mode sparse --voxel_size 0.30 \\
        --train_csv input_data/field_data/M.csv \\
        --test_csv  input_data/field_data/A.csv \\
        --bs 16 --binvox --aug --lrs --patience_lr 5

    # checks (no data needed)
    python train_v2.0.py --dryrun [--bs 1] [--dryrun_device cuda]   # PyTorch only
    python train_v2.0.py --selftest                                 # TorchSparse + GPU

    # evaluation only, from a saved checkpoint
    python train_v2.0.py --mode dense_match --voxel_size 0.30 \\
        --train_csv input_data/field_data/M.csv \\
        --test_csv  input_data/field_data/A.csv \\
        --job_id 155574 --array_id 1 \\
        --best_path Model_chp_155574_1/best_ep000085.pt --only_eval --binvox

WORKING DIRECTORY LAYOUT
    input_data/field_data/A.csv, M.csv   columns: kaid, v, h, d, vma, vku, vle
    input_data/voxels/A_dense_30cm.npz   voxels (N,60,60,120,1) uint16, plot_ids (N,)
    input_data/voxels/A_sparse_30cm.npz  coords, counts, offsets, plot_ids
    input_data/ALS/sp/<kaid>.las         minkowski_pc and kpconv only
    (the same files for M)

Runs are written to runs/<mode>_train<X>_<cm>cm_<jobid>/.
"""


# =============================================================================
# Imports
# =============================================================================

import os
import sys
import math
import glob
import argparse
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import r2_score

# TorchSparse — imported at module level so linters see it.
# Guarded so the script still runs in dense-only environments.
try:
    from torchsparse import SparseTensor
    from torchsparse import cat as sparse_cat
    from torchsparse.nn import Conv3d as SConv3d
    from torchsparse.nn import BatchNorm as SBN
except ImportError:
    SparseTensor = None   # sparse mode will raise a clear error at runtime

# MinkowskiEngine — optional, only needed for --mode minkowski
try:
    import MinkowskiEngine as ME
    _ME_AVAILABLE = True
except ImportError:
    ME = None
    _ME_AVAILABLE = False

DENSE_MODES = ("dense", "dense_match")   # modes that read dense voxel arrays

# =============================================================================
# CLI
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Dense / Sparse InceptionV3 for growing stock volume")

    # --- data ---
    p.add_argument("--mode",       required=True,
                   choices=["dense", "dense_match", "sparse", "sparset", "minkowski", "minkowski_pc", "kpconv"],
                   help="Model variant to train/evaluate "
                        "(dense_match = dense counterpart of sparse; sparset = sparse with tuning tweaks; "
                        "minkowski = Oehmcke SE-ResNet50 with MinkowskiEngine)")
    p.add_argument("--train_csv",  required=True,
                   help="Field CSV for the training dataset "
                        "(e.g. input_data/field_data/M.csv)")
    p.add_argument("--test_csv",   default=None,
                   help="Field CSV for the independent test dataset")
    p.add_argument("--voxel_dir",  default="input_data/voxels",
                   help="Root voxel directory (default: input_data/voxels)")
    p.add_argument("--als_dir",    default="input_data/ALS",
                   help="Directory of per-plot LAS files for minkowski_pc/kpconv mode")
    p.add_argument("--kpc_dl",     type=float, default=0.05,
                   help="KPConv first grid subsampling resolution in metres (default: 0.05)")
    p.add_argument("--kpc_neighbors", type=int, default=40,
                   help="KPConv max neighbors per point (default: 40)")
    p.add_argument("--pc_voxel_size", type=float, default=0.1,
                   help="Point cloud quantisation resolution in metres (default: 0.1)")
    p.add_argument("--pc_max_points", type=int, default=4096,
                   help="Max points per plot; excess are subsampled (default: 4096)")
    p.add_argument("--job_id",     default="",
                   help="Slurm array job ID (SLURM_ARRAY_JOB_ID)")
    p.add_argument("--array_id",   default="",
                   help="Slurm array task ID (SLURM_ARRAY_TASK_ID)")
    p.add_argument("--voxel_size", type=float, default=0.30,
                   help="Voxel size in metres — used for documentation only "
                        "(grid shape is inferred from the .npy files)")

    # --- preprocessing ---
    p.add_argument("--binvox",    action="store_true",
                   help="Convert point counts to binary (0/1) at load time")

    # --- train/val split ---
    p.add_argument("--n_strata",   type=int, default=5,
                   help="Number of V_tot quantile bins for stratified split (default: 5)")
    p.add_argument("--split_seed", type=int, default=42,
                   help="RNG seed for the stratified val/train split (default: 42)")

    # --- training ---
    p.add_argument("--epochs",    type=int,   default=2000,
                   help="Maximum training epochs (default: 2000)")
    p.add_argument("--bs",        type=int,   default=16,
                   help="Batch size (default: 16); augmentation doubles effective size")
    p.add_argument("--lr",        type=float, default=1e-4,
                   help="Initial learning rate (default: 1e-4)")
    p.add_argument("--eps",       type=float, default=1.0,
                   help="Adam epsilon (default: 1.0, matching original TF code)")
    p.add_argument("--aug",       action="store_true",
                   help="Augment training data with random 90/180/270° Z-axis rotations")
    p.add_argument("--val_freq",  type=int,   default=5,
                   help="Run validation every N epochs (default: 1)")
    p.add_argument("--patience",  type=int,   default=10,
                   help="Early stopping patience in validation rounds (default: 10)")
    p.add_argument("--lrs",       action="store_true",
                   help="Enable LR scheduling")
    p.add_argument("--patience_lr", type=int, default=3,
                   help="LR scheduler patience in validation rounds (default: 3)")
    p.add_argument("--lr_scheduler", default="step",
                   choices=["step", "cosine"],
                   help="LR scheduler type: step (halving on plateau) or "
                        "cosine (cosine annealing with warm restarts, "
                        "recommended for KPConv) (default: step)")
    p.add_argument("--cosine_t0", type=int, default=50,
                   help="T_0 for cosine annealing: epochs per first cycle (default: 50)")
    p.add_argument("--cosine_tmult", type=int, default=2,
                   help="T_mult for cosine annealing: cycle length multiplier (default: 2)")
    p.add_argument("--redux_pad", default="same", choices=["same", "valid"],
                   help="Padding for the first dimensionality reduction (default: same)")
    p.add_argument("--clip",      type=float, default=0.0,
                   help="Global gradient clip max-norm; 0 = disabled (default: 0)")
    p.add_argument("--tau",       type=float, default=1.0,
                   help="Softmax temperature for species proportions; "
                        "tau>1 softens predictions (default: 1.0 = standard softmax)")

    p.add_argument("--dm_init", default="match", choices=["match", "kaiming"],
                   help="dense_match initialisation: match = same std as the "
                        "Kaiming-normal init of the TorchSparse kernels (default), "
                        "kaiming = standard fan-in Kaiming normal")

    # --- eval only ---
    p.add_argument("--only_eval", action="store_true",
                   help="Skip training; load --best_path and run test evaluation")
    p.add_argument("--best_path", default=None,
                   help="Path to best model checkpoint for --only_eval")

    return p.parse_args()

# =============================================================================
# Field data loading and stratified split
# =============================================================================

# column name mapping: CSV names  →  internal names
_CSV_COLS  = {"kaid": "plot_id", "v": "V_tot", "h": "H",  "d": "D",
              "vma": "V_pine", "vku": "V_spruce", "vle": "V_decid"}
# Order matches TF model output: v, h, d, vma, vku, vle
FOR_ATTRS  = ["V_tot", "H", "D", "V_pine", "V_spruce", "V_decid"]
# H and D are scaled ×10 during training to match volume scale;
# SCALE maps each variable to its training multiplier
SCALE      = {"V_tot": 1.0, "H": 10.0, "D": 10.0,
              "V_pine": 1.0, "V_spruce": 1.0, "V_decid": 1.0}


def load_field_csv(csv_path: str) -> pd.DataFrame:
    """Read field CSV, rename to internal column names, return DataFrame."""
    df = pd.read_csv(csv_path)
    df = df.rename(columns=_CSV_COLS)
    for col in ["plot_id"] + FOR_ATTRS:
        if col not in df.columns:
            raise ValueError(f"Column '{col}' missing from {csv_path}. "
                             f"Available: {list(df.columns)}")
    # scale H and D ×10 to match volume scale during training
    df["H"] = df["H"] * 10.0
    df["D"] = df["D"] * 10.0
    df["plot_id"] = df["plot_id"].astype(int)
    return df.reset_index(drop=True)


def stratified_val_split(df: pd.DataFrame,
                         val_n: int,
                         n_strata: int,
                         random_seed: int = 42):
    """
    Stratified train / validation split.

    Stratification:  V_tot quantile bin  ×  dominant species.
    The plot with the highest V_tot is always kept in the training set.

    Returns
    -------
    val_idx, train_idx : pd.Index
    """
    rng = np.random.default_rng(random_seed)
    df  = df.copy()

    df["_vtot_bin"] = pd.qcut(df["V_tot"], q=n_strata,
                               labels=False, duplicates="drop")
    spec_cols       = ["V_pine", "V_spruce", "V_decid"]
    df["_dom_spec"] = df[spec_cols].idxmax(axis=1)
    df["_stratum"]  = df["_vtot_bin"].astype(str) + "_" + df["_dom_spec"]

    stratum_list = df["_stratum"].value_counts().index.tolist()
    n_total      = len(df)
    val_indices  = []

    for stratum in stratum_list:
        s_idx  = df.index[df["_stratum"] == stratum].tolist()
        n_pick = max(1, round(val_n * len(s_idx) / n_total))
        n_pick = min(n_pick, len(s_idx))
        val_indices.extend(rng.choice(s_idx, size=n_pick, replace=False).tolist())

    rng.shuffle(val_indices)
    if len(val_indices) > val_n:
        val_indices = val_indices[:val_n]
    elif len(val_indices) < val_n:
        remaining   = [i for i in df.index if i not in val_indices]
        extra       = rng.choice(remaining,
                                  size=val_n - len(val_indices),
                                  replace=False).tolist()
        val_indices.extend(extra)

    val_idx   = pd.Index(val_indices)
    train_idx = df.index.difference(val_idx)

    # guarantee the maximum V_tot plot is in training
    max_idx = df["V_tot"].idxmax()
    if max_idx in val_idx:
        rng2         = np.random.default_rng(99)
        candidates   = [i for i in train_idx if i != max_idx]
        swap_with    = int(rng2.choice(candidates))
        val_idx      = val_idx.drop(max_idx).append(pd.Index([swap_with]))
        train_idx    = train_idx.drop(swap_with).append(pd.Index([max_idx]))
        print(f"  Swapped max V_tot plot (idx={max_idx}, "
              f"V_tot={df.loc[max_idx,'V_tot']:.1f}) into training set")

    return val_idx, train_idx


# =============================================================================
# Voxel loading helpers
# =============================================================================

def _dataset_letter(csv_path: str) -> str:
    """Infer dataset letter (A or M) from the CSV filename."""
    stem = Path(csv_path).stem.upper()
    return stem[0]          # e.g. 'A.csv' → 'A'


# =============================================================================
# Voxel file loading  (one file per area, not one per plot)
# =============================================================================

def load_area_dense(voxel_dir: str, ds_letter: str, voxel_size: float):
    """
    Load the area-level dense voxel file produced by voxelize.py.
    File name uses integer cm tag, e.g. A_dense_30cm.npz.

    Returns
    -------
    voxels   : np.ndarray  shape (N, X, Y, Z, 1)  uint16
    plot_ids : np.ndarray  shape (N,)              int32
    """
    cm_tag   = str(round(voxel_size * 100))
    path     = os.path.join(voxel_dir, f"{ds_letter}_dense_{cm_tag}cm.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dense voxel file not found: {path}")
    data     = np.load(path)
    return data["voxels"], data["plot_ids"].astype(np.int32)


def load_area_sparse(voxel_dir: str, ds_letter: str, voxel_size: float):
    """
    Load the area-level sparse voxel file produced by voxelize.py.

    Returns
    -------
    coords   : np.ndarray  shape (total_occ, 3)  int16
    counts   : np.ndarray  shape (total_occ,)    uint16
    offsets  : np.ndarray  shape (N+1,)          int64   CSR row pointer
    plot_ids : np.ndarray  shape (N,)            int32
    """
    cm_tag = str(round(voxel_size * 100))
    data = np.load(os.path.join(voxel_dir, f"{ds_letter}_sparse_{cm_tag}cm.npz"))
    return (data["coords"].astype(np.int16),
            data["counts"].astype(np.uint16),
            data["offsets"].astype(np.int64),
            data["plot_ids"].astype(np.int32))


# =============================================================================
# PyTorch Datasets
# =============================================================================

class DenseVoxelDataset(Dataset):
    """
    Dataset for the dense model.

    Loads the whole area array into memory once (via mmap), then indexes by
    position.  plot_ids_subset selects which rows of the area array to expose.

    Each item: (x, y)
        x : torch.FloatTensor  (1, X, Y, Z)   — channels-first for PyTorch Conv3d
        y : torch.FloatTensor  (4,)            — [V_tot, V_pine, V_spruce, V_decid]
    """
    def __init__(self, plot_ids_subset, ys,
                 voxels: np.ndarray, area_plot_ids: np.ndarray,
                 binvox: bool = False):
        self.binvox  = binvox
        self.ys      = ys.astype(np.float32)   # (N, 4)

        # build position index: plot_id → row index in the area array
        pid_to_row = {int(pid): i for i, pid in enumerate(area_plot_ids)}
        self.row_indices = [pid_to_row[int(pid)] for pid in plot_ids_subset]
        self.voxels  = voxels   # memory-mapped (N_area, X, Y, Z, 1) uint16

    def __len__(self):
        return len(self.row_indices)

    def __getitem__(self, idx):
        arr = self.voxels[self.row_indices[idx]].astype(np.float32)  # (X,Y,Z,1)
        if self.binvox:
            arr = (arr > 0).astype(np.float32)
        # (X,Y,Z,1) → (1,X,Y,Z)  channels-first
        x = torch.from_numpy(arr.transpose(3, 0, 1, 2))
        y = torch.from_numpy(self.ys[idx])
        return x, y


class SparseVoxelDataset(Dataset):
    """
    Dataset for the sparse model.

    Holds the concatenated coords/counts arrays and the CSR offsets in memory.
    Each __getitem__ slices out the voxels for one plot using offsets.

    Each item: ((coords, feats), y)
        coords : torch.IntTensor   (N_occ, 3)
        feats  : torch.FloatTensor (N_occ, 1)
        y      : torch.FloatTensor (4,)
    """
    def __init__(self, plot_ids_subset, ys,
                 coords: np.ndarray, counts: np.ndarray,
                 offsets: np.ndarray, area_plot_ids: np.ndarray,
                 binvox: bool = False):
        self.binvox  = binvox
        self.ys      = ys.astype(np.float32)
        self.coords  = coords    # (total_occ, 3) int16
        self.counts  = counts    # (total_occ,)   uint16
        self.offsets = offsets   # (N_area+1,)    int64

        pid_to_row = {int(pid): i for i, pid in enumerate(area_plot_ids)}
        self.row_indices = [pid_to_row[int(pid)] for pid in plot_ids_subset]

    def __len__(self):
        return len(self.row_indices)

    def __getitem__(self, idx):
        row   = self.row_indices[idx]
        start = int(self.offsets[row])
        end   = int(self.offsets[row + 1])

        coords = self.coords[start:end].astype(np.int32)    # (M, 3)
        cts    = self.counts[start:end].astype(np.float32)  # (M,)
        if self.binvox:
            cts = (cts > 0).astype(np.float32)
        feats  = cts[:, None]                               # (M, 1)
        y      = torch.from_numpy(self.ys[idx])
        return (torch.from_numpy(coords), torch.from_numpy(feats)), y


# ---------------------------------------------------------------------------
# Collate functions
# ---------------------------------------------------------------------------

def dense_collate(batch):
    """Standard collate — stack xs and ys."""
    xs, ys = zip(*batch)
    return torch.stack(xs), torch.stack(ys)


def sparse_collate(batch):
    """
    Collate a list of (coords, feats), y  items into a batched SparseTensor.
    Prepends the batch index as coordinate column 0: coords → (B, X, Y, Z).
    """
    xy_list, y_list = zip(*batch)
    coords_list, feats_list = zip(*xy_list)
    batched_coords = []
    batched_feats  = []
    for b, (c, f) in enumerate(zip(coords_list, feats_list)):
        # prepend batch index
        batch_col = torch.full((c.shape[0], 1), b, dtype=torch.int32)
        batched_coords.append(torch.cat([batch_col, c], dim=1))
        batched_feats.append(f)
    coords = torch.cat(batched_coords, dim=0)   # (total_voxels, 4)  [b,x,y,z]
    feats  = torch.cat(batched_feats,  dim=0)   # (total_voxels, 1)
    ys     = torch.stack(y_list)                # (B, 4)
    return (coords, feats), ys


# =============================================================================
# Augmentation — Z-axis 90°/180°/270° rotation
# =============================================================================

def rot90_zaxis_dense(x: torch.Tensor, k: int) -> torch.Tensor:
    """
    Rotate a single (C, X, Y, Z) voxel tensor by k×90° around the Z axis.
    Matches the TF implementation exactly (only XY plane rotated, Z untouched).

    k=1:  swap X/Y then flip new X
    k=2:  flip both X and Y
    k=3:  swap X/Y then flip new Y
    """
    if k == 1:
        return x.transpose(1, 2).flip(1)    # (C,Y,X,Z) → flip X
    elif k == 2:
        return x.flip(1).flip(2)
    elif k == 3:
        return x.transpose(1, 2).flip(2)
    return x


def augment_dense_batch(xs: torch.Tensor) -> torch.Tensor:
    """
    For each sample in the batch choose a random k ∈ {1,2,3} and rotate.
    Returns a new batch of the same size (one rotated copy per sample).
    The caller concatenates original + rotated, doubling the effective batch.
    """
    rotated = []
    for i in range(xs.shape[0]):
        k = torch.randint(1, 4, (1,)).item()
        rotated.append(rot90_zaxis_dense(xs[i], k))
    return torch.stack(rotated)


def rot90_zaxis_sparse_coords(coords: torch.Tensor, k: int,
                               nx: int, ny: int) -> torch.Tensor:
    """
    Rotate sparse coordinates (B, X, Y, Z) by k×90° around the Z axis.
    nx, ny: grid dimensions so new coordinates remain non-negative.

    k=1: (x,y) → (ny-1-y, x)
    k=2: (x,y) → (nx-1-x, ny-1-y)
    k=3: (x,y) → (y, nx-1-x)
    """
    b = coords[:, 0:1]
    x = coords[:, 1:2]
    y = coords[:, 2:3]
    z = coords[:, 3:4]
    if k == 1:
        new_x = ny - 1 - y
        new_y = x
    elif k == 2:
        new_x = nx - 1 - x
        new_y = ny - 1 - y
    else:  # k == 3
        new_x = y
        new_y = nx - 1 - x
    return torch.cat([b, new_x, new_y, z], dim=1)


# =============================================================================
# =============================================================================
#
#  MODEL DEFINITIONS
#
# =============================================================================
# =============================================================================

# ---------------------------------------------------------------------------
# Shared building blocks
# ---------------------------------------------------------------------------

def _trunc_normal_(tensor, mean=0.0, std=0.05):
    """In-place truncated normal initialisation (±2σ clip), matching TF default."""
    nn.init.trunc_normal_(tensor, mean=mean, std=std, a=-2*std, b=2*std)


class ConvBNReLU(nn.Module):
    """Conv3d → BatchNorm3d → ReLU  (stem layers)."""
    def __init__(self, in_ch, out_ch, kernel, stride=1, padding=0):
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, kernel, stride=stride,
                              padding=padding, bias=True)
        self.bn   = nn.BatchNorm3d(out_ch, momentum=0.01)
        _trunc_normal_(self.conv.weight)
        nn.init.constant_(self.conv.bias, 0.1)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class ConvBNELU(nn.Module):
    """Conv3d → BatchNorm3d → ELU  (inception layers)."""
    def __init__(self, in_ch, out_ch, kernel, stride=1, padding=0):
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, kernel, stride=stride,
                              padding=padding, bias=True)
        self.bn   = nn.BatchNorm3d(out_ch, momentum=0.01)
        _trunc_normal_(self.conv.weight)
        nn.init.constant_(self.conv.bias, 0.1)

    def forward(self, x):
        return F.elu(self.bn(self.conv(x)))


# ---------------------------------------------------------------------------
# Inception modules — Dense (standard Conv3d)
# ---------------------------------------------------------------------------

class SameConvBNELU(nn.Module):
    """Conv3d with TF 'same' asymmetric padding → BatchNorm → ELU.
    Use this instead of ConvBNELU whenever the kernel has an even dimension."""
    def __init__(self, in_ch, out_ch, kernel):
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, kernel, padding=0, bias=True)
        self.bn   = nn.BatchNorm3d(out_ch, momentum=0.01)
        _trunc_normal_(self.conv.weight)
        nn.init.constant_(self.conv.bias, 0.1)

    def forward(self, x):
        return F.elu(self.bn(same_conv3d(self.conv, x)))


class SameConvBNReLU(nn.Module):
    """Conv3d with TF 'same' asymmetric padding → BatchNorm → ReLU.
    Use this instead of ConvBNReLU whenever the kernel has an even dimension."""
    def __init__(self, in_ch, out_ch, kernel):
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, kernel, padding=0, bias=True)
        self.bn   = nn.BatchNorm3d(out_ch, momentum=0.01)
        _trunc_normal_(self.conv.weight)
        nn.init.constant_(self.conv.bias, 0.1)

    def forward(self, x):
        return F.relu(self.bn(same_conv3d(self.conv, x)))


class DenseInceptionLayer1(nn.Module):
    """
    First inception module — no stride change.
    Four branches concatenated on the channel axis.
    Branches with even kernel dimensions use SameConvBNELU to preserve spatial size.
    """
    def __init__(self, in_ch, n_filters):
        super().__init__()
        # branch A: MaxPool same → 1×1×1
        self.a_conv = ConvBNELU(in_ch,  n_filters[0], (1,1,1), padding=0)
        # branch B: 1×1×1 → 2×2×3 → 2×2×3  (even XY kernel: use SameConvBNELU)
        self.b1 = ConvBNELU(    in_ch, 64,          (1,1,1), padding=0)
        self.b2 = SameConvBNELU(64,    96,          (2,2,3))
        self.b3 = SameConvBNELU(96,    n_filters[1],(2,2,3))
        # branch C: 1×1×1 → 3×3×4  (even Z kernel: use SameConvBNELU)
        self.c1 = ConvBNELU(    in_ch, 48,          (1,1,1), padding=0)
        self.c2 = SameConvBNELU(48,    n_filters[2],(3,3,4))
        # branch D: 1×1×1
        self.d1 = ConvBNELU(in_ch, n_filters[3],(1,1,1), padding=0)

    def forward(self, x):
        a = self.a_conv(same_maxpool3d(x, kernel_size=2, stride=1))
        b = self.b3(self.b2(self.b1(x)))
        c = self.c2(self.c1(x))
        d = self.d1(x)
        return torch.cat([a, b, c, d], dim=1)


class DenseInceptionLayer2(nn.Module):
    """
    Second inception module.  filter_z and spatial kernel sizes are computed
    from the input tensor shape at the first forward pass and cached.
    """
    def __init__(self, in_ch, n_filters1, n_filters2):
        super().__init__()
        self.in_ch      = in_ch
        self.n_filters1 = n_filters1
        self.n_filters2 = n_filters2
        self._built     = False

    def _build(self, x: torch.Tensor):
        """Lazy build: construct layers once we know the spatial dimensions."""
        _, C, X, Y, Z  = x.shape
        filter_z = Z // 2
        nf1, nf2 = self.n_filters1, self.n_filters2
        dev = x.device

        def mks(ic, oc, k):
            # All kernels use TF 'same' padding via SameConvBNELU
            return SameConvBNELU(ic, oc, k).to(dev)

        def mk1(ic, oc):
            return ConvBNELU(ic, oc, (1,1,1), padding=0).to(dev)

        # branch A: MaxPool same → 1×1×1
        self.a_conv = mk1(C, nf1[0])
        # branch B: factorised asymmetric convolutions — all same padding
        self.b1 = mk1(C,   nf2)
        self.b2 = mks(nf2, nf2,    (1,1,filter_z))
        self.b3 = mks(nf2, nf2,    (1,Y,1))
        self.b4 = mks(nf2, nf2,    (X,1,1))
        self.b5 = mks(nf2, nf1[1], (1,1,filter_z))
        # branch C
        self.c1 = mk1(C,   nf2)
        self.c2 = mks(nf2, nf2,    (1,1,filter_z))
        self.c3 = mks(nf2, nf2,    (X,1,1))
        self.c4 = mks(nf2, nf1[2], (1,Y,1))
        # branch D
        self.d1 = mk1(C, nf1[3])
        self._built = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._built:
            self._build(x)
        a = self.a_conv(same_maxpool3d(x, kernel_size=2, stride=1))
        b = self.b5(self.b4(self.b3(self.b2(self.b1(x)))))
        c = self.c4(self.c3(self.c2(self.c1(x))))
        d = self.d1(x)
        return torch.cat([a, b, c, d], dim=1)


class DenseElephantFoot(nn.Module):
    """
    Final inception module — wide parallel branches.
    """
    def __init__(self, in_ch):
        super().__init__()

        def mk(ic, oc, k, pad=0):
            return ConvBNELU(ic, oc, k, padding=pad)
        def mks(ic, oc, k):      # same-padding version for even kernels
            return SameConvBNELU(ic, oc, k)

        # branch A: MaxPool same → 1×1×1 → 192
        self.a_conv = mk(in_ch, 192, (1,1,1))
        # branch B: 1×1×1 → 2×2×2 → three parallel heads
        self.b1  = mk( in_ch, 448, (1,1,1))
        self.b2  = mks(448,   384, (2,2,2))
        self.b3a = mk( 384,   256, (1,1,3), pad=(0,0,1))
        self.b3b = mks(384,   256, (2,1,1))
        self.b3c = mks(384,   256, (1,2,1))
        # branch C: 1×1×1 → three parallel heads
        self.c1  = mk( in_ch, 384, (1,1,1))
        self.c2a = mk( 384,   256, (1,1,3), pad=(0,0,1))
        self.c2b = mks(384,   256, (2,1,1))
        self.c2c = mks(384,   256, (1,2,1))
        # branch D: 1×1×1 → 320
        self.d1 = mk(in_ch, 320, (1,1,1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a   = self.a_conv(same_maxpool3d(x, kernel_size=2, stride=1))
        b   = self.b2(self.b1(x))
        b3  = torch.cat([self.b3a(b), self.b3b(b), self.b3c(b)], dim=1)
        c   = self.c1(x)
        c2  = torch.cat([self.c2a(c), self.c2b(c), self.c2c(c)], dim=1)
        d   = self.d1(x)
        return torch.cat([a, b3, c2, d], dim=1)


# ---------------------------------------------------------------------------
# Dense reduction layers
# ---------------------------------------------------------------------------

class SameConvBNELUStride(nn.Module):
    """SameConvBNELU with configurable stride — needed for stride-2 reduction convs."""
    def __init__(self, in_ch, out_ch, kernel, stride=1):
        super().__init__()
        self.conv   = nn.Conv3d(in_ch, out_ch, kernel, stride=stride, padding=0, bias=True)
        self.bn     = nn.BatchNorm3d(out_ch, momentum=0.01)
        self.stride = stride
        _trunc_normal_(self.conv.weight)
        nn.init.constant_(self.conv.bias, 0.1)

    def forward(self, x):
        return F.elu(self.bn(same_conv3d(self.conv, x)))


class DenseReductionA(nn.Module):
    """
    First dimensionality reduction (stride-2, between InceptionLayer1 and 2).
    Three branches concatenated.
    Mirrors TF: b2 always same; b3/c1 use redux_pad (same or valid).
    """
    def __init__(self, in_ch, padding="same"):
        super().__init__()
        self.padding = padding

        # branch b: 1×1×1 → (2,2,2) same → (2,2,2) stride-2 redux_pad
        self.b1 = ConvBNELU(in_ch, 64,  (1,1,1), padding=0)
        self.b2 = SameConvBNELU(64, 96, (2,2,2))           # always same
        if padding == "valid":
            self.b3 = ConvBNELU(96,     96,  (2,2,2), stride=2, padding=0)
            self.c1 = ConvBNELU(in_ch, 384,  (2,2,2), stride=2, padding=0)
        else:
            self.b3 = SameConvBNELUStride(96,    96,  (2,2,2), stride=2)
            self.c1 = SameConvBNELUStride(in_ch, 384, (2,2,2), stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # branch a: MaxPool3d stride-2 with same or valid padding
        if self.padding == "same":
            a = same_maxpool3d(x, kernel_size=2, stride=2)
        else:
            a = F.max_pool3d(x, kernel_size=2, stride=2, padding=0)
        b = self.b3(self.b2(self.b1(x)))
        c = self.c1(x)
        return torch.cat([a, b, c], dim=1)


class DenseReductionB(nn.Module):
    """
    Second dimensionality reduction (between InceptionLayer2 and ElephantFoot).
    Lazy-built to access spatial dimensions.
    """
    def __init__(self, in_ch):
        super().__init__()
        self.in_ch  = in_ch
        self._built = False

    def _build(self, x: torch.Tensor):
        _, C, X, Y, Z = x.shape
        filter_z = Z // 2
        dev = x.device

        def mk(ic, oc, k, stride=1, pad=0):
            return ConvBNELU(ic, oc, k, stride=stride, padding=pad).to(dev)

        self.b1 = mk(C,   192, (1,1,1))
        self.b2 = SameConvBNELU(192, 192, (1,1,filter_z)).to(dev)
        self.b3 = SameConvBNELU(192, 192, (1,Y,1)).to(dev)
        self.b4 = SameConvBNELU(192, 192, (X,1,1)).to(dev)
        self.b5 = SameConvBNELUStride(192, 192, (2,2,2), stride=2).to(dev)
        self.c1 = mk(C,   192, (1,1,1))
        self.c2 = SameConvBNELUStride(192, 320, (2,2,2), stride=2).to(dev)
        self._built = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._built:
            self._build(x)
        a = same_maxpool3d(x, kernel_size=2, stride=2)
        b = self.b5(self.b4(self.b3(self.b2(self.b1(x)))))
        c = self.c2(self.c1(x))
        return torch.cat([a, b, c], dim=1)


# ---------------------------------------------------------------------------
# Dense IV3 model
# ---------------------------------------------------------------------------

class DenseIV3(nn.Module):
    """
    Dense InceptionV3 3D-CNN — exact PyTorch port of the TF/Keras reference.

    Input:  (B, 1, X, Y, Z)  float32   channels-first
    Output: (B, 4)            — [V_tot, V_pine, V_spruce, V_decid]
    """
    def __init__(self, redux_pad: str = "same"):
        super().__init__()

        def stem(ic, oc, k, stride=1, pad=0):
            return ConvBNReLU(ic, oc, k, stride=stride, padding=pad)

        # --- 5-layer stem ---
        # conv1, conv2: padding='valid' in TF — shrink spatially
        self.conv1 = stem(1,   32,  (2,2,3), stride=2)
        self.conv2 = stem(32,  32,  (2,2,3), stride=1)
        # conv3, conv5: padding='same' in TF — use SameConvBNReLU for even XY kernel
        self.conv3 = SameConvBNReLU(32,  64,  (2,2,3))
        self.conv4 = stem(64,  80,  (1,1,1), stride=1)
        self.conv5 = SameConvBNReLU(80,  192, (2,2,3))
        # pool3: (1,1,2) same, pool5: (2,2,2) stride=2 same — handled in forward

        # --- first inception set ---
        self.in1 = DenseInceptionLayer1(192,          [32, 96,  64, 64])
        self.in2 = DenseInceptionLayer1(32+96+64+64,  [64, 96,  64, 64])
        self.in3 = DenseInceptionLayer1(64+96+64+64,  [64, 96,  64, 64])

        # --- first reduction ---
        in3_out = 64 + 96 + 64 + 64    # 288
        self.redA = DenseReductionA(in3_out, padding=redux_pad)
        redA_out  = in3_out + 96 + 384  # MaxPool (288) + branch b (96) + branch c (384)

        # --- second inception set ---
        in2_out = 192 * 4              # 768
        self.in5 = DenseInceptionLayer2(redA_out, [192,192,192,192], 128)
        self.in6 = DenseInceptionLayer2(in2_out,  [192,192,192,192], 160)
        self.in7 = DenseInceptionLayer2(in2_out,  [192,192,192,192], 160)
        self.in8 = DenseInceptionLayer2(in2_out,  [192,192,192,192], 192)

        # --- second reduction (lazy) ---
        self.redB = DenseReductionB(in2_out)
        # redB output channels = in2_out(768) + 192 + 320 = 1280

        # --- ElephantFoot ×2 (lazy spatial dims not needed — all same-pad) ---
        self.el10 = DenseElephantFoot(768 + 192 + 320)   # 1280
        ef_out    = 192 + 256*3 + 256*3 + 320            # 2048
        self.el11 = DenseElephantFoot(ef_out)

        # --- output heads (order: v, h, d, vma, vku, vle — matches TF) ---
        self.fc_v    = nn.Linear(2048, 1)
        self.fc_h    = nn.Linear(2048, 1)
        self.fc_d    = nn.Linear(2048, 1)
        self.fc_vma  = nn.Linear(2048, 1)
        self.fc_vku  = nn.Linear(2048, 1)
        self.fc_vle  = nn.Linear(2048, 1)

        for fc in [self.fc_v, self.fc_h, self.fc_d,
                   self.fc_vma, self.fc_vku, self.fc_vle]:
            _trunc_normal_(fc.weight, std=0.05)
            nn.init.constant_(fc.bias, 0.1)
        self._tau = 1.0

    def set_tau(self, tau: float):
        self._tau = float(tau)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # --- stem ---
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = same_maxpool3d(x, kernel_size=2, stride=1)   # pool3: (1,1,2) same
        x = self.conv4(x)
        x = self.conv5(x)
        x = same_maxpool3d(x, kernel_size=2, stride=2)   # pool5: (2,2,2) stride=2 same

        # --- inception I ---
        x = self.in1(x)
        x = self.in2(x)
        x = self.in3(x)

        # --- reduction A ---
        x = self.redA(x)

        # --- inception II ---
        x = self.in5(x)
        x = self.in6(x)
        x = self.in7(x)
        x = self.in8(x)

        # --- reduction B ---
        x = self.redB(x)

        # --- elephant foot ---
        x = self.el10(x)
        x = self.el11(x)

        # --- global average pool → flatten ---
        x = x.mean(dim=[2, 3, 4])          # (B, 2048)

        # --- heads ---
        v_tot   = self.fc_v(x)             # (B, 1)
        h       = self.fc_h(x)             # (B, 1)
        d       = self.fc_d(x)             # (B, 1)
        vma_log = self.fc_vma(x)
        vku_log = self.fc_vku(x)
        vle_log = self.fc_vle(x)

        # softmax proportions × V_tot (temperature-scaled if tau > 1)
        logits  = torch.cat([vma_log, vku_log, vle_log], dim=1)
        props   = F.softmax(logits / self._tau, dim=1)
        v_spec  = props * v_tot             # (B, 3)

        return torch.cat([v_tot, h, d, v_spec], dim=1)  # (B, 6)


# =============================================================================
# =============================================================================
#  SPARSE MODEL
# =============================================================================
# =============================================================================

# ---------------------------------------------------------------------------
# Sparse building blocks (TorchSparse)
# ---------------------------------------------------------------------------

def _build_sparse_convbn(in_ch, out_ch, kernel, stride=1):
    """Return a TorchSparse Conv3d + BatchNorm + activation module."""

    class SparseConvBNELU(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = SConv3d(in_ch, out_ch, kernel_size=kernel, stride=stride)
            self.bn   = SBN(out_ch)
            if hasattr(self.conv, "kernel") and self.conv.kernel is not None:
                nn.init.kaiming_normal_(self.conv.kernel, nonlinearity="relu")
            if hasattr(self.conv, "bias") and self.conv.bias is not None:
                nn.init.constant_(self.conv.bias, 0.0)

        def forward(self, x):
            y = self.conv(x)
            y_bn = self.bn(y)
            y_bn.F = F.elu(y_bn.F)
            return y_bn

    return SparseConvBNELU()


class SparseInceptionLayer1(nn.Module):
    def __init__(self, in_ch, n_filters):
        super().__init__()
        self.a = _build_sparse_convbn(in_ch, n_filters[0], (1,1,1))
        self.b1 = _build_sparse_convbn(in_ch, 64, (1,1,1))
        self.b2 = _build_sparse_convbn(64, 96, (2,2,3))
        self.b3 = _build_sparse_convbn(96, n_filters[1], (2,2,3))
        self.c1 = _build_sparse_convbn(in_ch, 48, (1,1,1))
        self.c2 = _build_sparse_convbn(48, n_filters[2], (3,3,4))
        self.d  = _build_sparse_convbn(in_ch, n_filters[3], (1,1,1))

    def forward(self, x):
        a = self.a(x)
        b = self.b3(self.b2(self.b1(x)))
        c = self.c2(self.c1(x))
        d = self.d(x)
        return sparse_cat([a, b, c, d])


class SparseInceptionLayer2(nn.Module):
    def __init__(self, in_ch, n_filters1, n_filters2, filter_z=3):
        super().__init__()
        nf1, nf2 = n_filters1, n_filters2
        self.a  = _build_sparse_convbn(in_ch, nf1[0], (1,1,1))
        self.b1 = _build_sparse_convbn(in_ch, nf2, (1,1,1))
        self.b2 = _build_sparse_convbn(nf2, nf2, (1,1,filter_z))
        self.b3 = _build_sparse_convbn(nf2, nf2, (1,3,1))
        self.b4 = _build_sparse_convbn(nf2, nf2, (3,1,1))
        self.b5 = _build_sparse_convbn(nf2, nf1[1], (1,1,filter_z))
        self.c1 = _build_sparse_convbn(in_ch, nf2, (1,1,1))
        self.c2 = _build_sparse_convbn(nf2, nf2, (1,1,filter_z))
        self.c3 = _build_sparse_convbn(nf2, nf2, (3,1,1))
        self.c4 = _build_sparse_convbn(nf2, nf1[2], (1,3,1))
        self.d  = _build_sparse_convbn(in_ch, nf1[3], (1,1,1))

    def forward(self, x):
        a = self.a(x)
        b = self.b5(self.b4(self.b3(self.b2(self.b1(x)))))
        c = self.c4(self.c3(self.c2(self.c1(x))))
        d = self.d(x)
        return sparse_cat([a, b, c, d])


class SparseReductionA(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.b1 = _build_sparse_convbn(in_ch, 64,  (1,1,1))
        self.b2 = _build_sparse_convbn(64,    96,  (2,2,2))
        self.b3 = _build_sparse_convbn(96,    96,  (2,2,2), stride=2)
        self.c  = _build_sparse_convbn(in_ch, 384, (2,2,2), stride=2)
        # stride-2 pool is implemented as a stride-2 conv with matching in_ch
        self.a  = _build_sparse_convbn(in_ch, in_ch, (2,2,2), stride=2)

    def forward(self, x):
        a = self.a(x)
        b = self.b3(self.b2(self.b1(x)))
        c = self.c(x)
        return sparse_cat([a, b, c])


class SparseReductionB(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.b1 = _build_sparse_convbn(in_ch, 192, (1,1,1))
        self.b2 = _build_sparse_convbn(192, 192, (1,1,3))
        self.b3 = _build_sparse_convbn(192, 192, (1,3,1))
        self.b4 = _build_sparse_convbn(192, 192, (3,1,1))
        self.b5 = _build_sparse_convbn(192, 192, (2,2,2), stride=2)
        self.c1 = _build_sparse_convbn(in_ch, 192, (1,1,1))
        self.c2 = _build_sparse_convbn(192, 320, (2,2,2), stride=2)
        self.a  = _build_sparse_convbn(in_ch, in_ch, (2,2,2), stride=2)

    def forward(self, x):
        a = self.a(x)
        b = self.b5(self.b4(self.b3(self.b2(self.b1(x)))))
        c = self.c2(self.c1(x))
        return sparse_cat([a, b, c])


class SparseElephantFoot(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.a   = _build_sparse_convbn(in_ch, 192, (1,1,1))
        self.b1  = _build_sparse_convbn(in_ch, 448, (1,1,1))
        self.b2  = _build_sparse_convbn(448, 384, (2,2,2))
        self.b3a = _build_sparse_convbn(384, 256, (1,1,3))
        self.b3b = _build_sparse_convbn(384, 256, (2,1,1))
        self.b3c = _build_sparse_convbn(384, 256, (1,2,1))
        self.c1  = _build_sparse_convbn(in_ch, 384, (1,1,1))
        self.c2a = _build_sparse_convbn(384, 256, (1,1,3))
        self.c2b = _build_sparse_convbn(384, 256, (2,1,1))
        self.c2c = _build_sparse_convbn(384, 256, (1,2,1))
        self.d   = _build_sparse_convbn(in_ch, 320, (1,1,1))

    def forward(self, x):
        a  = self.a(x)
        b  = self.b2(self.b1(x))
        b3 = sparse_cat([self.b3a(b), self.b3b(b), self.b3c(b)])
        c  = self.c1(x)
        c2 = sparse_cat([self.c2a(c), self.c2b(c), self.c2c(c)])
        d  = self.d(x)
        return sparse_cat([a, b3, c2, d])


class SparseIV3(nn.Module):
    """
    Sparse InceptionV3 3D-CNN.

    Same stage structure as DenseIV3 (stem, 3x Inception 1, reduction A,
    4x Inception 2, reduction B, 2x elephant foot, average, heads) but NOT
    an exact copy: no maximum pooling, other kernel sizes in several
    modules, ELU in the stem, other initialisation and BatchNorm settings,
    average over occupied voxels (see the module docstring).  The exact
    dense counterpart of this class is DenseMatchedIV3.
    Input: TorchSparse SparseTensor (coords (B,X,Y,Z), feats (N,1))
    Output: (B, 6) — [V_tot, H, D, V_pine, V_spruce, V_decid]
    """
    def __init__(self):
        super().__init__()
        self.conv1 = _build_sparse_convbn(1,   32,  (2,2,3), stride=2)
        self.conv2 = _build_sparse_convbn(32,  32,  (2,2,3))
        self.conv3 = _build_sparse_convbn(32,  64,  (2,2,3))
        self.conv4 = _build_sparse_convbn(64,  80,  (1,1,1))
        self.conv5 = _build_sparse_convbn(80,  192, (2,2,3))

        self.in1  = SparseInceptionLayer1(192,         [32, 96,  64, 64])
        self.in2  = SparseInceptionLayer1(32+96+64+64, [64, 96,  64, 64])
        self.in3  = SparseInceptionLayer1(64+96+64+64, [64, 96,  64, 64])
        in3_out   = 64 + 96 + 64 + 64      # 288

        self.redA = SparseReductionA(in3_out)
        redA_out  = in3_out + 96 + 384      # 768

        in2_out   = 192 * 4                 # 768
        self.in5  = SparseInceptionLayer2(redA_out, [192,192,192,192], 128)
        self.in6  = SparseInceptionLayer2(in2_out,  [192,192,192,192], 160)
        self.in7  = SparseInceptionLayer2(in2_out,  [192,192,192,192], 160)
        self.in8  = SparseInceptionLayer2(in2_out,  [192,192,192,192], 192)

        self.redB = SparseReductionB(in2_out)
        redB_out  = in2_out + 192 + 320     # 1280

        self.el10 = SparseElephantFoot(redB_out)
        ef_out    = 192 + 256*3 + 256*3 + 320  # 2048
        self.el11 = SparseElephantFoot(ef_out)

        # output heads — identical to dense (order: v, h, d, vma, vku, vle)
        self.fc_v   = nn.Linear(2048, 1)
        self.fc_h   = nn.Linear(2048, 1)
        self.fc_d   = nn.Linear(2048, 1)
        self.fc_vma = nn.Linear(2048, 1)
        self.fc_vku = nn.Linear(2048, 1)
        self.fc_vle = nn.Linear(2048, 1)
        for fc in [self.fc_v, self.fc_h, self.fc_d,
                   self.fc_vma, self.fc_vku, self.fc_vle]:
            _trunc_normal_(fc.weight, std=0.05)
            nn.init.constant_(fc.bias, 0.1)
        self._tau = 1.0

    def set_tau(self, tau: float):
        self._tau = float(tau)

    def forward(self, x):
        """x : TorchSparse SparseTensor"""
        x = self.conv5(self.conv4(self.conv3(self.conv2(self.conv1(x)))))
        x = self.in3(self.in2(self.in1(x)))
        x = self.redA(x)
        x = self.in8(self.in7(self.in6(self.in5(x))))
        x = self.redB(x)
        x = self.el11(self.el10(x))

        # --- global average pool over occupied voxels per batch item ---
        coords = x.coords                               # (total_voxels, 4)
        feats  = x.feats                                # (total_voxels, C)
        b_idx  = coords[:, 0].long()
        B      = int(b_idx.max().item()) + 1
        pooled = torch.zeros(B, feats.shape[1],
                             device=feats.device, dtype=feats.dtype)
        pooled.index_add_(0, b_idx, feats)
        counts_per = torch.bincount(b_idx, minlength=B).clamp(min=1)
        pooled = pooled / counts_per.unsqueeze(1).to(feats.dtype)  # (B, 2048)

        v_tot   = self.fc_v(pooled)
        h       = self.fc_h(pooled)
        d       = self.fc_d(pooled)
        vma_log = self.fc_vma(pooled)
        vku_log = self.fc_vku(pooled)
        vle_log = self.fc_vle(pooled)
        logits  = torch.cat([vma_log, vku_log, vle_log], dim=1)
        props   = F.softmax(logits / self._tau, dim=1)
        v_spec  = props * v_tot
        return torch.cat([v_tot, h, d, v_spec], dim=1)


class SparseIV3Tuned(nn.Module):
    """
    Sparse InceptionV3 3D-CNN with tuning tweaks (sparset mode).

    Same backbone as SparseIV3. Additional components:
    1. Dropout(0.3) before heads: reduces overfitting on sparse GAP features,
       which are noisier than dense ones due to variable voxel occupancy.
    2. softplus on V_tot: enforces non-negative volume without dead-neuron
       risk of ReLU, allowing gradient flow for all activations.
    3. Softmax temperature (tau=1.5): softens species proportion predictions,
       reducing overconfident single-species allocation in ambiguous plots.
    Training differences (in train() for sparset mode):
    4. AdamW(weight_decay=1e-4): decoupled weight decay gives better
       regularisation than L2 penalty in Adam for sparse gradient updates.
    5. MSE loss (same as other modes): SmoothL1 was tested but caused high
       between-run variance due to interaction with the softmax species head.
    6. Gradient clipping (max_norm=1.0): stabilises training where gradient
       magnitudes are uneven across occupied voxels in sparse convolutions.
    """
    SPECIES_TAU = 1.5

    def __init__(self):
        super().__init__()
        self.conv1 = _build_sparse_convbn(1,   32,  (2,2,3), stride=2)
        self.conv2 = _build_sparse_convbn(32,  32,  (2,2,3))
        self.conv3 = _build_sparse_convbn(32,  64,  (2,2,3))
        self.conv4 = _build_sparse_convbn(64,  80,  (1,1,1))
        self.conv5 = _build_sparse_convbn(80,  192, (2,2,3))
        self.in1  = SparseInceptionLayer1(192,         [32, 96,  64, 64])
        self.in2  = SparseInceptionLayer1(32+96+64+64, [64, 96,  64, 64])
        self.in3  = SparseInceptionLayer1(64+96+64+64, [64, 96,  64, 64])
        in3_out   = 64 + 96 + 64 + 64
        self.redA = SparseReductionA(in3_out)
        redA_out  = in3_out + 96 + 384
        in2_out   = 192 * 4
        self.in5  = SparseInceptionLayer2(redA_out, [192,192,192,192], 128)
        self.in6  = SparseInceptionLayer2(in2_out,  [192,192,192,192], 160)
        self.in7  = SparseInceptionLayer2(in2_out,  [192,192,192,192], 160)
        self.in8  = SparseInceptionLayer2(in2_out,  [192,192,192,192], 192)
        self.redB = SparseReductionB(in2_out)
        redB_out  = in2_out + 192 + 320
        self.el10 = SparseElephantFoot(redB_out)
        ef_out    = 192 + 256*3 + 256*3 + 320
        self.el11 = SparseElephantFoot(ef_out)
        # tweak 1
        self.dropout = nn.Dropout(p=0.3)
        # output heads
        self.fc_v   = nn.Linear(2048, 1)
        self.fc_h   = nn.Linear(2048, 1)
        self.fc_d   = nn.Linear(2048, 1)
        self.fc_vma = nn.Linear(2048, 1)
        self.fc_vku = nn.Linear(2048, 1)
        self.fc_vle = nn.Linear(2048, 1)
        for fc in [self.fc_v, self.fc_h, self.fc_d,
                   self.fc_vma, self.fc_vku, self.fc_vle]:
            _trunc_normal_(fc.weight, std=0.05)
            nn.init.constant_(fc.bias, 0.1)

    def forward(self, x):
        x = self.conv5(self.conv4(self.conv3(self.conv2(self.conv1(x)))))
        x = self.in3(self.in2(self.in1(x)))
        x = self.redA(x)
        x = self.in8(self.in7(self.in6(self.in5(x))))
        x = self.redB(x)
        x = self.el11(self.el10(x))
        coords = x.coords
        feats  = x.feats
        b_idx  = coords[:, 0].long()
        B      = int(b_idx.max().item()) + 1
        pooled = torch.zeros(B, feats.shape[1],
                             device=feats.device, dtype=feats.dtype)
        pooled.index_add_(0, b_idx, feats)
        counts_per = torch.bincount(b_idx, minlength=B).clamp(min=1)
        pooled = pooled / counts_per.unsqueeze(1).to(feats.dtype)
        # tweak 1: dropout on pooled features before heads
        pooled  = self.dropout(pooled)
        # tweak 2: softplus ensures non-negative volume
        v_tot   = F.softplus(self.fc_v(pooled))
        h       = self.fc_h(pooled)
        d       = self.fc_d(pooled)
        vma_log = self.fc_vma(pooled)
        vku_log = self.fc_vku(pooled)
        vle_log = self.fc_vle(pooled)
        # tweak 3: temperature-scaled softmax for softer species proportions
        logits  = torch.cat([vma_log, vku_log, vle_log], dim=1)
        props   = F.softmax(logits / self.SPECIES_TAU, dim=1)
        v_spec  = props * v_tot
        return torch.cat([v_tot, h, d, v_spec], dim=1)


# =============================================================================
# =============================================================================
#  DENSE-MATCHED MODEL  (new in v2.0)
# =============================================================================
# =============================================================================
#
# DenseMatchedIV3 is the dense-convolution counterpart of SparseIV3.
#
# The layer classes below are generated from the SparseIV3 source text by
# renaming (SparseX -> DMX, _build_sparse_convbn -> _build_dm_convbn,
# sparse_cat -> _dm_cat), so the list of layers, channel numbers, kernel sizes
# and strides is the same by construction.  Only the convolution type differs:
#
#   SparseIV3                              DenseMatchedIV3
#   -------------------------------------  ------------------------------------
#   TorchSparse Conv3d (occupied voxels)   torch Conv3d on the whole grid
#   BatchNorm over occupied voxels         BatchNorm over all voxels
#   global average over occupied voxels    global average over all positions
#   Kaiming-normal init of TorchSparse     same standard deviation (see below)
#     kernels, no bias
#   BatchNorm defaults (momentum 0.1)      BatchNorm defaults (momentum 0.1)
#   ELU after every conv + BN              ELU after every conv + BN
#
# Window placement (found with --selftest on the installed TorchSparse).
# For stride-1 convolutions the kernel volume decides:
#   odd volume  (all sizes odd, e.g. 1x1x3, 3x1x1): centred window, offsets
#               -(k-1)//2 ... k//2 per axis;
#   even volume (e.g. 2x1x1, 2x2x2, 2x2x3, 3x3x4): the window starts at the
#               output position on EVERY axis, offsets 0 ... k-1 (so the odd
#               axis of a 2x2x3 kernel is not centred either).
# _ts_before() encodes this and _ts_pad3d() pads the dense grid so that a plain
# (padding=0) Conv3d reproduces exactly these windows.  This differs from
# TensorFlow 'same' padding, which is why same_conv3d() is not used here.
# For strided convolutions TorchSparse stores the output coordinates in output
# units (input coordinate / stride; the tensor stride is only metadata), the
# window of output j starts at j*stride - before, and later stride-1
# convolutions step one unit of the current grid.  All of this is verified by
# --selftest.
#
# Known remaining differences (all intrinsic to dense vs sparse convolution,
# or negligible):
#   * A dense convolution also produces output at empty positions, so
#     activations spread into empty space and bias/BatchNorm make empty
#     positions non-zero.  A TorchSparse stride-1 convolution only writes to
#     the input's occupied positions.
#   * BatchNorm statistics and the final average include empty positions.
#
# Both assumptions about TorchSparse (window offsets and kernel initialisation)
# are checked against the installed library by:  python train_v2.0.py --selftest
#
# Cost: without max pooling the first three Inception modules run at
# 30 x 30 x 60 positions (the TF-style DenseIV3 runs them at 15 x 15 x 29), so
# memory and time per epoch are several times those of DenseIV3.  Reduce --bs
# if the GPU runs out of memory.

_DM_CFG = {"init": "match"}      # "match" or "kaiming"; set by DenseMatchedIV3


def _triple(v):
    """int -> (v, v, v); sequence -> tuple of ints."""
    if isinstance(v, int):
        return (v, v, v)
    return tuple(int(i) for i in v)


def _ts_before(kernel):
    """Left padding per axis: window start offset relative to the output."""
    kernel = _triple(kernel)
    if (kernel[0] * kernel[1] * kernel[2]) % 2 == 0:
        return (0, 0, 0)
    return tuple((k - 1) // 2 for k in kernel)


def _ts_pad3d(x, kernel, stride):
    """
    Zero-pad x (B, C, X, Y, Z) so that a Conv3d with padding=0 uses the same
    windows as a TorchSparse convolution with the given kernel and stride.

    Output j covers inputs  j*stride - before ... j*stride - before + k - 1
    with before from _ts_before(); there are ceil(n / stride) outputs per axis.
    """
    kernel, stride = _triple(kernel), _triple(stride)
    befores = _ts_before(kernel)
    pads = []
    for n, k, s, before in zip(reversed(tuple(x.shape[2:])), reversed(kernel),
                               reversed(stride), reversed(befores)):
        n_out  = -(-int(n) // s)                       # ceil(n / s)
        after  = max((n_out - 1) * s + k - int(n) - before, 0)
        pads  += [before, after]
    if any(pads):
        x = F.pad(x, pads)
    return x


def _ts_kaiming_std(in_ch, out_ch, kernel_volume):
    """
    Standard deviation produced by nn.init.kaiming_normal_(kernel,
    nonlinearity="relu") on a TorchSparse kernel parameter.

    TorchSparse stores kernels as (kernel_volume, in, out), or (in, out) when
    the kernel volume is 1.  torch computes fan_in from dims 1 and 2 onward, so
    fan_in = in * out for volume > 1 and fan_in = out for volume 1 (this is
    not the textbook in * kernel_volume).  It is replicated so that the initial
    weight scale equals that of SparseIV3.
    """
    fan_in = in_ch * out_ch if kernel_volume > 1 else out_ch
    return math.sqrt(2.0 / fan_in)


class DMConvBNELU(nn.Module):
    """Conv3d (no bias) -> BatchNorm3d (defaults) -> ELU, TorchSparse windows."""
    def __init__(self, in_ch, out_ch, kernel, stride=1):
        super().__init__()
        self.kernel = _triple(kernel)
        self.stride = _triple(stride)
        self.conv = nn.Conv3d(in_ch, out_ch, self.kernel, stride=self.stride,
                              padding=0, bias=False)
        self.bn = nn.BatchNorm3d(out_ch)
        kvol = self.kernel[0] * self.kernel[1] * self.kernel[2]
        if _DM_CFG["init"] == "match":
            nn.init.normal_(self.conv.weight, mean=0.0,
                            std=_ts_kaiming_std(in_ch, out_ch, kvol))
        else:
            nn.init.kaiming_normal_(self.conv.weight, nonlinearity="relu")

    def forward(self, x):
        x = _ts_pad3d(x, self.kernel, self.stride)
        return F.elu(self.bn(self.conv(x)))


def _build_dm_convbn(in_ch, out_ch, kernel, stride=1):
    """Same signature as _build_sparse_convbn."""
    return DMConvBNELU(in_ch, out_ch, kernel, stride)


def _dm_cat(xs):
    """Channel concatenation (counterpart of torchsparse.cat)."""
    return torch.cat(xs, dim=1)


# --- layer classes generated from the Sparse* source text -------------------

class DMInceptionLayer1(nn.Module):
    def __init__(self, in_ch, n_filters):
        super().__init__()
        self.a = _build_dm_convbn(in_ch, n_filters[0], (1,1,1))
        self.b1 = _build_dm_convbn(in_ch, 64, (1,1,1))
        self.b2 = _build_dm_convbn(64, 96, (2,2,3))
        self.b3 = _build_dm_convbn(96, n_filters[1], (2,2,3))
        self.c1 = _build_dm_convbn(in_ch, 48, (1,1,1))
        self.c2 = _build_dm_convbn(48, n_filters[2], (3,3,4))
        self.d  = _build_dm_convbn(in_ch, n_filters[3], (1,1,1))

    def forward(self, x):
        a = self.a(x)
        b = self.b3(self.b2(self.b1(x)))
        c = self.c2(self.c1(x))
        d = self.d(x)
        return _dm_cat([a, b, c, d])


class DMInceptionLayer2(nn.Module):
    def __init__(self, in_ch, n_filters1, n_filters2, filter_z=3):
        super().__init__()
        nf1, nf2 = n_filters1, n_filters2
        self.a  = _build_dm_convbn(in_ch, nf1[0], (1,1,1))
        self.b1 = _build_dm_convbn(in_ch, nf2, (1,1,1))
        self.b2 = _build_dm_convbn(nf2, nf2, (1,1,filter_z))
        self.b3 = _build_dm_convbn(nf2, nf2, (1,3,1))
        self.b4 = _build_dm_convbn(nf2, nf2, (3,1,1))
        self.b5 = _build_dm_convbn(nf2, nf1[1], (1,1,filter_z))
        self.c1 = _build_dm_convbn(in_ch, nf2, (1,1,1))
        self.c2 = _build_dm_convbn(nf2, nf2, (1,1,filter_z))
        self.c3 = _build_dm_convbn(nf2, nf2, (3,1,1))
        self.c4 = _build_dm_convbn(nf2, nf1[2], (1,3,1))
        self.d  = _build_dm_convbn(in_ch, nf1[3], (1,1,1))

    def forward(self, x):
        a = self.a(x)
        b = self.b5(self.b4(self.b3(self.b2(self.b1(x)))))
        c = self.c4(self.c3(self.c2(self.c1(x))))
        d = self.d(x)
        return _dm_cat([a, b, c, d])


class DMReductionA(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.b1 = _build_dm_convbn(in_ch, 64,  (1,1,1))
        self.b2 = _build_dm_convbn(64,    96,  (2,2,2))
        self.b3 = _build_dm_convbn(96,    96,  (2,2,2), stride=2)
        self.c  = _build_dm_convbn(in_ch, 384, (2,2,2), stride=2)
        # stride-2 pool is implemented as a stride-2 conv with matching in_ch
        self.a  = _build_dm_convbn(in_ch, in_ch, (2,2,2), stride=2)

    def forward(self, x):
        a = self.a(x)
        b = self.b3(self.b2(self.b1(x)))
        c = self.c(x)
        return _dm_cat([a, b, c])


class DMReductionB(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.b1 = _build_dm_convbn(in_ch, 192, (1,1,1))
        self.b2 = _build_dm_convbn(192, 192, (1,1,3))
        self.b3 = _build_dm_convbn(192, 192, (1,3,1))
        self.b4 = _build_dm_convbn(192, 192, (3,1,1))
        self.b5 = _build_dm_convbn(192, 192, (2,2,2), stride=2)
        self.c1 = _build_dm_convbn(in_ch, 192, (1,1,1))
        self.c2 = _build_dm_convbn(192, 320, (2,2,2), stride=2)
        self.a  = _build_dm_convbn(in_ch, in_ch, (2,2,2), stride=2)

    def forward(self, x):
        a = self.a(x)
        b = self.b5(self.b4(self.b3(self.b2(self.b1(x)))))
        c = self.c2(self.c1(x))
        return _dm_cat([a, b, c])


class DMElephantFoot(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.a   = _build_dm_convbn(in_ch, 192, (1,1,1))
        self.b1  = _build_dm_convbn(in_ch, 448, (1,1,1))
        self.b2  = _build_dm_convbn(448, 384, (2,2,2))
        self.b3a = _build_dm_convbn(384, 256, (1,1,3))
        self.b3b = _build_dm_convbn(384, 256, (2,1,1))
        self.b3c = _build_dm_convbn(384, 256, (1,2,1))
        self.c1  = _build_dm_convbn(in_ch, 384, (1,1,1))
        self.c2a = _build_dm_convbn(384, 256, (1,1,3))
        self.c2b = _build_dm_convbn(384, 256, (2,1,1))
        self.c2c = _build_dm_convbn(384, 256, (1,2,1))
        self.d   = _build_dm_convbn(in_ch, 320, (1,1,1))

    def forward(self, x):
        a  = self.a(x)
        b  = self.b2(self.b1(x))
        b3 = _dm_cat([self.b3a(b), self.b3b(b), self.b3c(b)])
        c  = self.c1(x)
        c2 = _dm_cat([self.c2a(c), self.c2b(c), self.c2c(c)])
        d  = self.d(x)
        return _dm_cat([a, b3, c2, d])


class DenseMatchedIV3(nn.Module):
    """
    Dense-convolution counterpart of SparseIV3 (mode dense_match).

    The layers are generated from the SparseIV3 source (see the DENSE-MATCHED
    MODEL section above), so channels, kernel sizes and strides are the same.
    Convolutions are plain torch Conv3d on the whole grid, padded so that the
    windows are those of TorchSparse.  No maximum pooling.
    Input:  (B, 1, X, Y, Z) float32, channels-first (as DenseIV3)
    Output: (B, 6) — [V_tot, H, D, V_pine, V_spruce, V_decid]
    """
    def __init__(self, init: str = "match"):
        super().__init__()
        _DM_CFG["init"] = init     # read by DMConvBNELU when the layers are built
        self.conv1 = _build_dm_convbn(1,   32,  (2,2,3), stride=2)
        self.conv2 = _build_dm_convbn(32,  32,  (2,2,3))
        self.conv3 = _build_dm_convbn(32,  64,  (2,2,3))
        self.conv4 = _build_dm_convbn(64,  80,  (1,1,1))
        self.conv5 = _build_dm_convbn(80,  192, (2,2,3))

        self.in1  = DMInceptionLayer1(192,         [32, 96,  64, 64])
        self.in2  = DMInceptionLayer1(32+96+64+64, [64, 96,  64, 64])
        self.in3  = DMInceptionLayer1(64+96+64+64, [64, 96,  64, 64])
        in3_out   = 64 + 96 + 64 + 64      # 288

        self.redA = DMReductionA(in3_out)
        redA_out  = in3_out + 96 + 384      # 768

        in2_out   = 192 * 4                 # 768
        self.in5  = DMInceptionLayer2(redA_out, [192,192,192,192], 128)
        self.in6  = DMInceptionLayer2(in2_out,  [192,192,192,192], 160)
        self.in7  = DMInceptionLayer2(in2_out,  [192,192,192,192], 160)
        self.in8  = DMInceptionLayer2(in2_out,  [192,192,192,192], 192)

        self.redB = DMReductionB(in2_out)
        redB_out  = in2_out + 192 + 320     # 1280

        self.el10 = DMElephantFoot(redB_out)
        ef_out    = 192 + 256*3 + 256*3 + 320  # 2048
        self.el11 = DMElephantFoot(ef_out)

        # output heads — identical to dense (order: v, h, d, vma, vku, vle)
        self.fc_v   = nn.Linear(2048, 1)
        self.fc_h   = nn.Linear(2048, 1)
        self.fc_d   = nn.Linear(2048, 1)
        self.fc_vma = nn.Linear(2048, 1)
        self.fc_vku = nn.Linear(2048, 1)
        self.fc_vle = nn.Linear(2048, 1)
        for fc in [self.fc_v, self.fc_h, self.fc_d,
                   self.fc_vma, self.fc_vku, self.fc_vle]:
            _trunc_normal_(fc.weight, std=0.05)
            nn.init.constant_(fc.bias, 0.1)
        self._tau = 1.0

    def set_tau(self, tau: float):
        self._tau = float(tau)

    def forward(self, x):
        """x : (B, 1, X, Y, Z) float tensor"""
        x = self.conv5(self.conv4(self.conv3(self.conv2(self.conv1(x)))))
        x = self.in3(self.in2(self.in1(x)))
        x = self.redA(x)
        x = self.in8(self.in7(self.in6(self.in5(x))))
        x = self.redB(x)
        x = self.el11(self.el10(x))

        # --- global average pool over ALL positions (dense convolution) ---
        pooled = x.mean(dim=[2, 3, 4])                  # (B, 2048)

        v_tot   = self.fc_v(pooled)
        h       = self.fc_h(pooled)
        d       = self.fc_d(pooled)
        vma_log = self.fc_vma(pooled)
        vku_log = self.fc_vku(pooled)
        vle_log = self.fc_vle(pooled)
        logits  = torch.cat([vma_log, vku_log, vle_log], dim=1)
        props   = F.softmax(logits / self._tau, dim=1)
        v_spec  = props * v_tot
        return torch.cat([v_tot, h, d, v_spec], dim=1)


# --- self-test and dry run -------------------------------------------------

def dryrun(batch: int = 1, device: str = "cpu"):
    """
    Build DenseMatchedIV3, push a random binary voxel grid through it and print
    the output shape of every stage.  Needs only PyTorch (no TorchSparse).
    Usage:  python train_v2.0.py --dryrun [--bs 1] [--dryrun_device cuda]
    """
    model = DenseMatchedIV3().to(device).eval()
    names = ["conv1", "conv2", "conv3", "conv4", "conv5", "in1", "in2", "in3",
             "redA", "in5", "in6", "in7", "in8", "redB", "el10", "el11"]
    hooks = [getattr(model, n).register_forward_hook(
                 lambda m, i, o, n=n: print(f"  {n:6s} -> {tuple(o.shape)}"))
             for n in names]
    x = (torch.rand(batch, 1, 60, 60, 120, device=device) < 0.02).float()
    with torch.no_grad():
        y = model(x)
    for h in hooks:
        h.remove()
    n_par = sum(p.numel() for p in model.parameters())
    print(f"output {tuple(y.shape)}   trainable parameters: {n_par:,}")
    if SparseTensor is not None:
        n_sp = sum(p.numel() for p in SparseIV3().parameters())
        print(f"SparseIV3 parameters: {n_sp:,}   "
              f"({'equal' if n_sp == n_par else 'DIFFERENT'})")


@torch.no_grad()
def selftest():
    """
    Check the two assumptions behind DenseMatchedIV3 against the installed
    TorchSparse (needs a CUDA GPU):
      1. window placement: with an all-ones kernel the output of a TorchSparse
         convolution is the sum over its window, which must equal the dense
         convolution of _ts_pad3d(); stride-1 outputs must sit exactly on the
         input's occupied positions;
      2. initialisation: standard deviation of kaiming_normal_ on the
         TorchSparse kernel equals _ts_kaiming_std().
    Usage:  python train_v2.0.py --selftest
    """
    if SparseTensor is None:
        raise SystemExit("selftest needs TorchSparse (import failed).")
    if not torch.cuda.is_available():
        raise SystemExit("selftest needs a CUDA GPU (TorchSparse runs on GPU).")
    dev   = "cuda"
    rng   = np.random.default_rng(0)
    shape = (11, 13, 17)            # odd sizes on purpose
    n_occ = 250
    all_ok = True

    def make_input():
        flat  = rng.choice(int(np.prod(shape)), size=n_occ, replace=False)
        xyz   = np.stack(np.unravel_index(flat, shape), axis=1).astype(np.int32)
        feats = (rng.random((n_occ, 1)) + 0.5).astype(np.float32)
        return xyz, feats

    def to_sparse(xyz, feats):
        c = np.concatenate([np.zeros((len(xyz), 1), np.int32), xyz], axis=1)
        return SparseTensor(coords=torch.from_numpy(c).to(dev),
                            feats=torch.from_numpy(feats).to(dev))

    def to_dense(xyz, feats):
        d = torch.zeros(1, 1, *shape)
        i = torch.from_numpy(xyz).long()
        d[0, 0, i[:, 0], i[:, 1], i[:, 2]] = torch.from_numpy(feats[:, 0])
        return d

    def ones_conv(k, s):
        conv = SConv3d(1, 1, kernel_size=k, stride=s).to(dev)
        conv.kernel.data.fill_(1.0)
        if getattr(conv, "bias", None) is not None:
            conv.bias.data.zero_()
        return conv

    def dense_ones(d, k, s):
        k, s = _triple(k), _triple(s)
        return F.conv3d(_ts_pad3d(d, k, s), torch.ones(1, 1, *k), stride=s)

    def compare(out, dense_out, ts):
        oc = out.coords.cpu().numpy()
        of = out.feats.cpu().numpy()[:, 0]
        idx = oc[:, 1:] // ts
        aligned = bool(((oc[:, 1:] % ts) == 0).all())
        inside  = (idx < np.array(dense_out.shape[2:])).all(axis=1)
        i = torch.from_numpy(idx[inside]).long()
        vals = dense_out[0, 0, i[:, 0], i[:, 1], i[:, 2]].numpy()
        diff = float(np.abs(vals - of[inside]).max()) if inside.any() else float("nan")
        return oc, aligned, int((~inside).sum()), diff

    def scan(xyz, feats, oc, of, k, m=1, tol=2e-2):
        """Find window starts that reproduce the TorchSparse output: the output
        stored at coordinate o sums the input voxels m*o-b ... m*o-b+k-1 per
        axis (m = 1: coordinates are in input units; m = stride: in output
        units); return all matching b."""
        pad = 2 * max(k)
        D = np.zeros(tuple(n + 2 * pad for n in shape), np.float32)
        D[xyz[:, 0] + pad, xyz[:, 1] + pad, xyz[:, 2] + pad] = feats[:, 0]
        hits = []
        for bx in range(-k[0] + 1, k[0] + 1):
            for by in range(-k[1] + 1, k[1] + 1):
                for bz in range(-k[2] + 1, k[2] + 1):
                    b = np.array([bx, by, bz])
                    vals = np.empty(len(oc), np.float32)
                    for n, o in enumerate(oc[:, 1:]):
                        lo = m * o - b + pad
                        vals[n] = D[lo[0]:lo[0] + k[0], lo[1]:lo[1] + k[1],
                                    lo[2]:lo[2] + k[2]].sum()
                    if np.abs(vals - of).max() < tol:
                        hits.append((bx, by, bz))
        return hits

    TOL = 2e-2      # TorchSparse seems to compute in reduced precision (~1e-3)
    print("1. window placement (all-ones kernel)")
    cases = [((1,1,1), 1), ((2,2,3), 1), ((3,3,4), 1), ((1,1,3), 1), ((3,1,1), 1),
             ((2,1,1), 1), ((1,2,1), 1), ((2,2,2), 1), ((2,2,2), 2), ((2,2,3), 2)]
    for k, s in cases:
        xyz, feats = make_input()
        out  = ones_conv(k, s)(to_sparse(xyz, feats))
        dout = dense_ones(to_dense(xyz, feats), k, s)
        oc, aligned, n_out, diff = compare(out, dout, 1)   # coordinates are in output units
        same_set = True
        if s == 1:
            same_set = (set(map(tuple, oc[:, 1:].tolist())) ==
                        set(map(tuple, xyz.tolist())))
        ok = diff < TOL and same_set
        all_ok &= ok
        print(f"   kernel {k} stride {s}: outputs {len(oc)}, outside dense range "
              f"{n_out}, max |diff| {diff:.2e}, stride-1 keeps input set "
              f"{same_set} -> "
              f"{'OK' if ok else 'MISMATCH'}")
        if not ok:
            of_ = out.feats.cpu().numpy()[:, 0]
            kk  = _triple(k)
            exp = _ts_before(kk)
            print(f"      assumed window start b = {exp}")
            for m in sorted({1, s}):
                hits = scan(xyz, feats, oc, of_, kk, m=m)
                print(f"      coordinates in {'input' if m == 1 else 'output'} "
                      f"units (window start {m}*o-b): matching b = "
                      f"{hits if hits else 'none'}")
            if s > 1:
                print(f"      output coordinate range {oc[:, 1:].min(0).tolist()} to "
                      f"{oc[:, 1:].max(0).tolist()} (input grid {list(shape)}), "
                      f"tensor stride {getattr(out, 'stride', None)}, "
                      f"first rows {oc[:4, 1:].tolist()}")

    print("   chain: (2,2,2) stride 2, then (2,2,3) stride 1 and (1,1,3) stride 1")
    for k2 in [(2,2,3), (1,1,3), (3,1,1)]:
        xyz, feats = make_input()
        st  = to_sparse(xyz, feats)
        o1  = ones_conv((2,2,2), 2)(st)
        o2  = ones_conv(k2, 1)(o1)
        d1  = dense_ones(to_dense(xyz, feats), (2,2,2), 2)
        oc1 = o1.coords.cpu().numpy()[:, 1:]       # stored in output units
        mask = torch.zeros_like(d1)
        i = torch.from_numpy(oc1).long()
        inside = (i < torch.tensor(d1.shape[2:])).all(dim=1)
        i = i[inside]
        mask[0, 0, i[:, 0], i[:, 1], i[:, 2]] = 1.0
        d2 = dense_ones(d1 * mask, k2, 1)
        _, aligned, n_out, diff = compare(o2, d2, 1)
        ok = diff < TOL
        all_ok &= ok
        print(f"   second kernel {k2}: outside dense range {n_out}, "
              f"max |diff| {diff:.2e} -> {'OK' if ok else 'MISMATCH'}")
        if not ok:
            import itertools
            c1 = o1.coords.cpu().numpy()[:, 1:]
            f1 = o1.feats.detach().cpu().numpy()[:, 0]
            c2 = o2.coords.cpu().numpy()[:, 1:]
            f2 = o2.feats.detach().cpu().numpy()[:, 0]
            table = {tuple(c): float(f) for c, f in zip(c1.tolist(), f1)}
            hits = []
            for u in (1, 2):
                for b in itertools.product(*[range(-kd + 1, kd + 1) for kd in k2]):
                    good = True
                    for c, f in zip(c2.tolist(), f2):
                        tot = 0.0
                        for d in itertools.product(*[range(kd) for kd in k2]):
                            key = tuple(c[a] + u * (d[a] - b[a]) for a in range(3))
                            tot += table.get(key, 0.0)
                        if abs(tot - f) > TOL:
                            good = False
                            break
                    if good:
                        hits.append((u, b))
            print(f"      second-level window = c + u*(d - b): matching (u, b) = "
                  f"{hits if hits else 'none'}")

    print("2. initialisation (std of kaiming_normal_ on the TorchSparse kernel)")
    for i_ch, o_ch, k in [(32, 32, (2,2,3)), (64, 80, (1,1,1)),
                          (192, 96, (3,3,4)), (448, 384, (2,2,2))]:
        conv = SConv3d(i_ch, o_ch, kernel_size=k)
        nn.init.kaiming_normal_(conv.kernel, nonlinearity="relu")
        emp = float(conv.kernel.std())
        exp = _ts_kaiming_std(i_ch, o_ch, k[0] * k[1] * k[2])
        ok  = abs(emp / exp - 1.0) < 0.05
        all_ok &= ok
        print(f"   in {i_ch} out {o_ch} kernel {k}: kernel shape "
              f"{tuple(conv.kernel.shape)}, std {emp:.5f}, expected {exp:.5f} "
              f"-> {'OK' if ok else 'MISMATCH'}")

    n_sp = sum(p.numel() for p in SparseIV3().parameters())
    n_dm = sum(p.numel() for p in DenseMatchedIV3().parameters())
    ok = n_sp == n_dm
    all_ok &= ok
    print(f"3. parameters: SparseIV3 {n_sp:,}  DenseMatchedIV3 {n_dm:,} "
          f"-> {'OK' if ok else 'DIFFERENT'}")
    print("SELFTEST " + ("PASSED" if all_ok else "FAILED: see MISMATCH lines above"))


# =============================================================================
# Helper: TF-style 'same' MaxPool3d
# =============================================================================

def _tf_same_pad(in_sz: int, kernel: int, stride: int):
    """
    Compute TF 'same' asymmetric padding for one spatial dimension.
    Returns (pad_before, pad_after) such that output = ceil(in_sz / stride).
    """
    import math
    out   = math.ceil(in_sz / stride)
    total = max((out - 1) * stride + kernel - in_sz, 0)
    return total // 2, total - total // 2


def same_maxpool3d(x: torch.Tensor, kernel_size: int, stride: int) -> torch.Tensor:
    """MaxPool3d with exact TF 'same' padding for any kernel and stride."""
    dims = x.shape[2:]   # (X, Y, Z)
    pads = []
    for d in reversed(dims):   # F.pad order: last dim first
        pb, pa = _tf_same_pad(int(d), kernel_size, stride)
        pads += [pb, pa]
    x = F.pad(x, pads)
    return F.max_pool3d(x, kernel_size=kernel_size, stride=stride, padding=0)


def same_conv3d(conv: nn.Conv3d, x: torch.Tensor) -> torch.Tensor:
    """Conv3d with exact TF 'same' padding for any kernel and stride."""
    dims   = x.shape[2:]          # (X, Y, Z)
    kernel = conv.kernel_size     # (kX, kY, kZ)
    stride = conv.stride          # (sX, sY, sZ)
    pads   = []
    for d, k, s in zip(reversed(dims), reversed(kernel), reversed(stride)):
        pb, pa = _tf_same_pad(int(d), int(k), int(s))
        pads += [pb, pa]
    x = F.pad(x, pads)
    return conv(x)


# =============================================================================
# Metrics
# =============================================================================

def eval_metrics(obs: np.ndarray, pred: np.ndarray, varname: str) -> dict:
    """RMSE, relative RMSE, bias, relative bias, R², Lin's CCC."""
    obs  = obs.astype(float);  pred = pred.astype(float)
    mu   = obs.mean()
    rmse = np.sqrt(np.mean((pred - obs) ** 2))
    bias = np.mean(pred - obs)
    r2   = float(r2_score(obs, pred))
    rel_rmse = rmse / mu * 100.0 if mu > 0 else float("nan")
    rel_bias = bias / mu * 100.0 if mu > 0 else float("nan")
    ccc_num  = 2 * np.cov(obs, pred, ddof=0)[0, 1]
    ccc_den  = (np.var(obs, ddof=0) + np.var(pred, ddof=0)
                + (mu - pred.mean()) ** 2)
    ccc      = float(ccc_num / ccc_den) if ccc_den > 0 else float("nan")
    return dict(variable=varname, n=len(obs),
                mean_obs=round(mu, 2),      std_obs=round(obs.std(), 2),
                mean_pred=round(pred.mean(), 2),
                rmse=round(rmse, 2),        rel_rmse=round(rel_rmse, 1),
                bias=round(bias, 2),        rel_bias=round(rel_bias, 1),
                r2=round(r2, 3),            ccc=round(ccc, 3))


# =============================================================================
# Training helpers
# =============================================================================

def mse_loss(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(pred, y)


def run_predictions(model, loader, device: str, mode: str) -> np.ndarray:
    """Run inference over a DataLoader; return (N, 4) predictions."""
    model.eval()
    preds = []
    with torch.no_grad():
        for batch_x, _ in loader:
            if mode in ("sparse", "sparset"):
                coords, feats = batch_x
                st = SparseTensor(
                    coords=coords.to(device),
                    feats=feats.to(device))
                pred = model(st)
            elif mode in ("minkowski", "minkowski_pc"):
                coords, feats = batch_x
                st = ME.SparseTensor(
                    features=feats.float().to(device),
                    coordinates=coords.int().to(device))
                pred = model(st)
            elif mode == "kpconv":
                pred = model(batch_x)
            else:
                pred = model(batch_x.to(device))
            preds.append(pred.cpu().float().numpy())
    return np.concatenate(preds, axis=0)


# =============================================================================
# Main train function
# =============================================================================

def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    n_workers = max(0, int(os.environ.get("SLURM_CPUS_PER_TASK", 1)) - 1)
    print(f"DataLoader workers: {n_workers}")

    # --- output directories ---
    # run_id: combines mode, dataset, job and array IDs
    # group dir (shared): runs/dense_trainM_<jobid>/
    # per-task:  logs/training_log_<arrayid>.log
    #            predictions/test_predictions_<arrayid>.csv
    #            Model_chp_<jobid>_<arrayid>/   (weights, stays in WD)
    ds_letter_tag = _dataset_letter(args.train_csv)
    id_tag        = f"_{args.job_id}" if args.job_id else ""
    array_tag     = f"_{args.array_id}" if args.array_id else ""
    cm_tag        = str(round(args.voxel_size * 100))
    group_tag     = f"{args.mode}_train{ds_letter_tag}_{cm_tag}cm{id_tag}"
    run_dir  = os.path.join("runs", group_tag)
    log_dir  = os.path.join(run_dir, "logs")
    pred_dir = os.path.join(run_dir, "predictions")
    out_dir  = os.path.join(run_dir, "out")
    w_dir    = f"Model_chp{id_tag}{array_tag}" if args.job_id else "Model_chp"
    for d in [log_dir, pred_dir, out_dir, w_dir]:
        os.makedirs(d, exist_ok=True)

    # --- field data ---
    df_all     = load_field_csv(args.train_csv)
    ds_letter  = _dataset_letter(args.train_csv)
    print(f"Loaded {len(df_all)} plots from {args.train_csv}  (dataset: {ds_letter})")

    # --- stratified split (15 % of plots reserved for validation) ---
    val_n = max(1, round(0.15 * len(df_all)))
    print(f"Val size: {val_n} ({val_n/len(df_all)*100:.1f}% of {len(df_all)} plots)")
    val_idx, train_idx = stratified_val_split(
        df_all, val_n, args.n_strata, args.split_seed)
    df_train = df_all.loc[train_idx].reset_index(drop=True)
    df_val   = df_all.loc[val_idx].reset_index(drop=True)
    print(f"Train: {len(df_train)}   Val: {len(df_val)}")

    ys_train = df_train[FOR_ATTRS].to_numpy(dtype=np.float32)
    ys_val   = df_val[FOR_ATTRS].to_numpy(dtype=np.float32)

    # --- load area voxel files (once, shared between train and val) ---
    if args.mode in DENSE_MODES:
        print("Loading dense voxel array...", flush=True)
        voxels, area_pids = load_area_dense(args.voxel_dir, ds_letter, args.voxel_size)
        train_ds = DenseVoxelDataset(df_train["plot_id"], ys_train,
                                      voxels, area_pids, args.binvox)
        val_ds   = DenseVoxelDataset(df_val["plot_id"],   ys_val,
                                      voxels, area_pids, args.binvox)
        collate_fn_tr = dense_collate
        collate_fn_va = dense_collate
    elif args.mode == "minkowski_pc":
        from models.me_pointcloud import PointCloudDataset, pc_collate
        print("Loading point clouds from LAS files …", flush=True)
        train_ds = PointCloudDataset(df_train["plot_id"], ys_train,
                                      args.als_dir, args.pc_voxel_size,
                                      args.pc_max_points, args.binvox)
        val_ds   = PointCloudDataset(df_val["plot_id"], ys_val,
                                      args.als_dir, args.pc_voxel_size,
                                      args.pc_max_points, args.binvox)
        collate_fn_tr = pc_collate
        collate_fn_va = pc_collate
    elif args.mode == "kpconv":
        from models.kpconv_forest import KPConvDataset, kpconv_collate_fn
        print("Loading point clouds for KPConv …", flush=True)
        train_ds = KPConvDataset(df_train["plot_id"], ys_train,
                                  args.als_dir, args.binvox,
                                  augment=args.aug)
        val_ds   = KPConvDataset(df_val["plot_id"], ys_val,
                                  args.als_dir, args.binvox,
                                  augment=False)
        _kpc_collate = kpconv_collate_fn(
            first_dl=args.kpc_dl,
            n_layers=4,
            max_neighbors=args.kpc_neighbors)
        collate_fn_tr = _kpc_collate
        collate_fn_va = _kpc_collate
    else:   # sparse, sparset or minkowski — same data pipeline
        print("Loading sparse voxel arrays …", flush=True)
        sp_coords, sp_counts, sp_offsets, area_pids = load_area_sparse(
            args.voxel_dir, ds_letter, args.voxel_size)
        train_ds = SparseVoxelDataset(df_train["plot_id"], ys_train,
                                       sp_coords, sp_counts, sp_offsets,
                                       area_pids, args.binvox)
        val_ds   = SparseVoxelDataset(df_val["plot_id"],   ys_val,
                                       sp_coords, sp_counts, sp_offsets,
                                       area_pids, args.binvox)
        collate_fn_tr = sparse_collate
        collate_fn_va = sparse_collate

    train_loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True,
                              collate_fn=collate_fn_tr,
                              num_workers=n_workers,
                              pin_memory=(n_workers > 0 and device == "cuda"),
                              drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.bs, shuffle=False,
                              collate_fn=collate_fn_va,
                              num_workers=n_workers,
                              pin_memory=(n_workers > 0 and device == "cuda"))

    # --- model ---
    if args.mode == "dense":
        model = DenseIV3(redux_pad=args.redux_pad).to(device)
    elif args.mode == "dense_match":
        model = DenseMatchedIV3(init=args.dm_init).to(device)
    elif args.mode == "sparse":
        model = SparseIV3().to(device)
    elif args.mode == "sparset":
        model = SparseIV3Tuned().to(device)
    elif args.mode == "minkowski":
        if not _ME_AVAILABLE:
            raise RuntimeError(
                "--mode minkowski requires MinkowskiEngine. "
                "Activate the sparse3dme conda env.")
        from models.oehmcke_minkowski import OehmckeMinkowskiSENet50
        model = OehmckeMinkowskiSENet50(in_channels=1).to(device)
    elif args.mode == "minkowski_pc":
        if not _ME_AVAILABLE:
            raise RuntimeError(
                "--mode minkowski_pc requires MinkowskiEngine. "
                "Activate the sparse3dme conda env.")
        from models.me_pointcloud import OehmckeMinkowskiPC
        model = OehmckeMinkowskiPC(in_channels=1).to(device)
    else:   # kpconv
        from models.kpconv_forest import KPConvForest
        model = KPConvForest(
            in_features_dim=3,
            first_subsampling_dl=args.kpc_dl).to(device)
    if hasattr(model, "set_tau") and args.tau != 1.0:
        model.set_tau(args.tau)
        print(f"Softmax temperature tau={args.tau}")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {args.mode}  |  trainable params: {n_params:,}")



    # --- optimizer ---
    # tweak 4 (sparset): AdamW with decoupled weight decay
    if args.mode == "sparset":
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                      weight_decay=1e-4)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=args.eps)

    # cosine annealing scheduler (only when --lrs --lr_scheduler cosine)
    cosine_scheduler = None
    if args.lrs and args.lr_scheduler == "cosine":
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=args.cosine_t0, T_mult=args.cosine_tmult,
            eta_min=args.lr * 1e-4)
        print(f"Cosine annealing LR: T_0={args.cosine_t0} T_mult={args.cosine_tmult} eta_min={args.lr*1e-4:.2e}")

    # --- logging (format mirrors the original TF implementation) ---
    log_train_path = os.path.join(log_dir, f"training_log{array_tag}.log")
    log_val_path   = os.path.join(log_dir, f"validation_log{array_tag}.log")
    log_train = open(log_train_path, "w", buffering=1)   # line-buffered
    log_val   = open(log_val_path,   "w", buffering=1)
    print("epoch;train_loss;train_rmse", file=log_train, flush=True)
    print(f"{'epoch':>6}  {'val_loss':>10}  {'val_rmse':>9}  {'patience':>8}  {'lr':>10}",
          file=log_val, flush=True)
    print("-" * 52, file=log_val, flush=True)

    best_val_loss = math.inf
    wait          = 0
    wait_lr       = 0
    lr            = args.lr
    best_path     = os.path.join(w_dir, "best_model.pt")
    start_time    = datetime.now()

    for epoch in range(1, args.epochs + 1):

        # --- LR halving ---
        if args.lrs:
            if args.lr_scheduler == "cosine":
                cosine_scheduler.step(epoch - 1)
                lr = optimizer.param_groups[0]["lr"]
            elif wait_lr >= args.patience_lr:
                lr = lr * 0.5
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
                wait_lr = 0
                print(f"  LR → {lr:.2e}")

        # ---- training ----
        model.train()
        train_loss_sum = 0.0
        n_batches      = 0

        for batch_x, batch_y in train_loader:
            batch_y = batch_y.to(device)

            # augmentation: random Z-rotation, concatenate original + rotated
            if args.mode in DENSE_MODES:
                batch_x = batch_x.to(device)
                if args.aug:
                    aug_x = augment_dense_batch(batch_x)
                    batch_x = torch.cat([batch_x, aug_x], dim=0)
                    batch_y = torch.cat([batch_y, batch_y], dim=0)
                pred = model(batch_x)

            elif args.mode in ("minkowski", "minkowski_pc"):
                coords, feats = batch_x
                coords = coords.to(device)
                feats  = feats.to(device)
                if args.aug:
                    B    = int(batch_y.shape[0])
                    nx   = int(coords[:, 1].max().item()) + 1
                    ny   = int(coords[:, 2].max().item()) + 1
                    k    = torch.randint(1, 4, (1,)).item()
                    coords_aug = rot90_zaxis_sparse_coords(coords, k, nx, ny)
                    coords_aug[:, 0] += B
                    coords  = torch.cat([coords, coords_aug], dim=0)
                    feats   = torch.cat([feats,  feats],      dim=0)
                    batch_y = torch.cat([batch_y, batch_y],   dim=0)
                st   = ME.SparseTensor(features=feats.float(),
                                       coordinates=coords.int())
                pred = model(st)
            elif args.mode == "kpconv":
                pred = model(batch_x)

            else:   # sparse / sparset
                coords, feats = batch_x
                coords = coords.to(device)
                feats  = feats.to(device)

                if args.aug:
                    B    = int(batch_y.shape[0])
                    # grid dims from coords (exclude batch col)
                    nx   = int(coords[:, 1].max().item()) + 1
                    ny   = int(coords[:, 2].max().item()) + 1
                    k    = torch.randint(1, 4, (1,)).item()
                    coords_aug = rot90_zaxis_sparse_coords(coords, k, nx, ny)
                    # shift batch indices of augmented copies by B
                    coords_aug[:, 0] += B
                    coords = torch.cat([coords, coords_aug], dim=0)
                    feats  = torch.cat([feats,  feats],      dim=0)
                    batch_y = torch.cat([batch_y, batch_y],  dim=0)

                st   = SparseTensor(coords=coords, feats=feats)
                pred = model(st)

            optimizer.zero_grad(set_to_none=True)
            # MSE loss used for all modes — SmoothL1 was tested for sparset but
            # caused high between-run variance due to interaction with the
            # softmax species head, so reverted to MSE for stability.
            loss = mse_loss(pred, batch_y)
            loss.backward()
            # tweak 6 (sparset): gradient clipping at 1.0; also respects --clip
            if args.mode == "sparset":
                clip_val = args.clip if args.clip > 0 else 1.0
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_val)
            elif args.clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            optimizer.step()

            train_loss_sum += loss.item()
            n_batches      += 1

        avg_train  = train_loss_sum / max(n_batches, 1)
        train_rmse = math.sqrt(avg_train)

        # train log: semicolon-separated, matches original TF format
        print(f"{epoch};{avg_train:.1f};{train_rmse:.1f}",
              file=log_train, flush=True)

        # ---- validation ----
        val_round = (epoch % args.val_freq == 0) or (epoch == args.epochs)
        if not val_round:
            continue

        model.eval()
        val_loss_sum  = 0.0
        val_sq_all    = 0.0   # sum of squared errors across all outputs × samples
        val_n_plots   = 0
        val_n_outputs = 0     # n_plots × 4, for RootMeanSquaredError over all outputs

        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_y = batch_y.to(device)
                if args.mode in DENSE_MODES:
                    pred = model(batch_x.to(device))
                elif args.mode in ("minkowski", "minkowski_pc"):
                    coords, feats = batch_x
                    st   = ME.SparseTensor(features=feats.float().to(device),
                                           coordinates=coords.int().to(device))
                    pred = model(st)
                elif args.mode == "kpconv":
                    pred = model(batch_x)
                else:
                    coords, feats = batch_x
                    st   = SparseTensor(coords=coords.to(device),
                                        feats=feats.to(device))
                    pred = model(st)
                B = batch_y.shape[0]
                val_loss_sum  += mse_loss(pred, batch_y).item() * B
                # RootMeanSquaredError: sum of (pred-true)^2 over all elements
                val_sq_all    += ((pred - batch_y) ** 2).sum().item()
                val_n_plots   += B
                val_n_outputs += B * batch_y.shape[1]   # B × 4

        # val_loss: mean MSE (matches best-model criterion)
        avg_val  = val_loss_sum / max(val_n_plots, 1)
        # val_rmse: RMSE over all outputs × samples, matching TF RootMeanSquaredError
        val_rmse = math.sqrt(val_sq_all / max(val_n_outputs, 1))

        wait    += 1
        wait_lr += 1
        improved = avg_val < best_val_loss

        if improved:
            best_val_loss = avg_val
            wait = 0; wait_lr = 0
            for old_ckpt in glob.glob(os.path.join(w_dir, "best_ep*.pt")):
                os.remove(old_ckpt)
            best_path = os.path.join(w_dir, f"best_ep{epoch:06d}.pt")
            torch.save({"epoch": epoch,
                        "model_state": model.state_dict(),
                        "val_loss": avg_val}, best_path)

        # stdout: matches TF interact-mode output
        mem_str = ""
        if device == "cuda":
            mem_str = (f"  peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
                       f" allocated, {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB reserved")
        t_s = int((datetime.now() - start_time).total_seconds())
        print(f"val loss: {avg_val:.1f}  val RMSE: {val_rmse:.1f}  "
              f"patience {wait}/{args.patience}{mem_str}  elapsed {t_s} s", flush=True)

        # validation log: fixed-width, matches original TF format exactly
        print(f"{epoch:>6}  {avg_val:>10.1f}  {val_rmse:>9.1f}  "
              f"{wait:>8}  {lr:>10.3e}",
              file=log_val, flush=True)

        if wait >= args.patience:
            elapsed = str(timedelta(seconds=int((datetime.now()-start_time).total_seconds())))
            print(f"\nEarly stopping after {elapsed}", flush=True)
            break

    elapsed = str(timedelta(seconds=int((datetime.now()-start_time).total_seconds())))
    print(f"\nTraining completed in {elapsed}", flush=True)
    if device == "cuda":
        print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB allocated, "
              f"{torch.cuda.max_memory_reserved() / 2**30:.1f} GiB reserved", flush=True)
    print(f"Best val_loss={best_val_loss:.1f}  → {best_path}")

    log_train.close()
    log_val.close()
    return best_path, pred_dir, array_tag


# =============================================================================
# Test-set evaluation
# =============================================================================

def evaluate_test(args, best_path: str, pred_dir: str, array_tag: str = ""):
    """Load best weights, run on test set, save predictions + metrics CSV."""
    if args.test_csv is None:
        print("No --test_csv provided, skipping test evaluation.")
        return

    device    = "cuda" if torch.cuda.is_available() else "cpu"
    df_test   = load_field_csv(args.test_csv)
    test_letter = _dataset_letter(args.test_csv)
    ys_test   = df_test[FOR_ATTRS].to_numpy(dtype=np.float32)

    if args.mode in DENSE_MODES:
        voxels, area_pids = load_area_dense(args.voxel_dir, test_letter, args.voxel_size)
        test_ds    = DenseVoxelDataset(df_test["plot_id"], ys_test,
                                        voxels, area_pids, args.binvox)
        collate_fn = dense_collate
        if args.mode == "dense_match":
            model  = DenseMatchedIV3(init=args.dm_init).to(device)
        else:
            model  = DenseIV3(redux_pad=args.redux_pad).to(device)
    elif args.mode == "sparse":
        sp_coords, sp_counts, sp_offsets, area_pids = load_area_sparse(
            args.voxel_dir, test_letter, args.voxel_size)
        test_ds    = SparseVoxelDataset(df_test["plot_id"], ys_test,
                                         sp_coords, sp_counts, sp_offsets,
                                         area_pids, args.binvox)
        collate_fn = sparse_collate
        model      = SparseIV3().to(device)
    elif args.mode == "sparset":
        sp_coords, sp_counts, sp_offsets, area_pids = load_area_sparse(
            args.voxel_dir, test_letter, args.voxel_size)
        test_ds    = SparseVoxelDataset(df_test["plot_id"], ys_test,
                                         sp_coords, sp_counts, sp_offsets,
                                         area_pids, args.binvox)
        collate_fn = sparse_collate
        model      = SparseIV3Tuned().to(device)
    elif args.mode == "minkowski":
        if not _ME_AVAILABLE:
            raise RuntimeError("--mode minkowski requires MinkowskiEngine")
        from models.oehmcke_minkowski import OehmckeMinkowskiSENet50
        sp_coords, sp_counts, sp_offsets, area_pids = load_area_sparse(
            args.voxel_dir, test_letter, args.voxel_size)
        test_ds    = SparseVoxelDataset(df_test["plot_id"], ys_test,
                                         sp_coords, sp_counts, sp_offsets,
                                         area_pids, args.binvox)
        collate_fn = sparse_collate
        model      = OehmckeMinkowskiSENet50(in_channels=1).to(device)
    elif args.mode == "minkowski_pc":
        if not _ME_AVAILABLE:
            raise RuntimeError("--mode minkowski_pc requires MinkowskiEngine")
        from models.me_pointcloud import PointCloudDataset, pc_collate, OehmckeMinkowskiPC
        test_ds    = PointCloudDataset(df_test["plot_id"], ys_test,
                                        args.als_dir, args.pc_voxel_size,
                                        args.pc_max_points, args.binvox)
        collate_fn = pc_collate
        model      = OehmckeMinkowskiPC(in_channels=1).to(device)
    else:   # kpconv
        from models.kpconv_forest import KPConvDataset, kpconv_collate_fn, KPConvForest
        test_ds    = KPConvDataset(df_test["plot_id"], ys_test,
                                    args.als_dir, args.binvox)
        collate_fn = kpconv_collate_fn(
            first_dl=args.kpc_dl,
            n_layers=4,
            max_neighbors=args.kpc_neighbors)
        model      = KPConvForest(
            in_features_dim=3,
            first_subsampling_dl=args.kpc_dl).to(device)

    n_workers   = max(0, int(os.environ.get("SLURM_CPUS_PER_TASK", 1)) - 1)
    test_loader = DataLoader(test_ds, batch_size=args.bs, shuffle=False,
                              collate_fn=collate_fn, num_workers=n_workers,
                              pin_memory=(n_workers > 0 and device == "cuda"))

    # Trigger lazy-built layers (DenseInceptionLayer2, DenseReductionB)
    # before loading state_dict — without this, their sub-layers don't exist yet.
    if args.mode == "dense":
        with torch.no_grad():
            dummy = next(iter(test_loader))
            dummy_x = dummy[0].to(device)
            _ = model(dummy_x)
        model.train(False)

    if hasattr(model, "set_tau") and args.tau != 1.0:
        model.set_tau(args.tau)
    ckpt = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded weights from {best_path}  (epoch {ckpt.get('epoch','?')})")

    test_preds = run_predictions(model, test_loader, device, args.mode)

    # --- unscale H and D (÷10) back to natural units before metrics/save ---
    scale_arr = np.array([SCALE[v] for v in FOR_ATTRS], dtype=np.float32)
    ys_test_nat  = ys_test  / scale_arr          # observed in natural units
    test_preds_nat = test_preds / scale_arr       # predicted in natural units

    # --- metrics ---
    metrics_rows = [eval_metrics(ys_test_nat[:, i], test_preds_nat[:, i], v)
                    for i, v in enumerate(FOR_ATTRS)]
    metrics_df   = pd.DataFrame(metrics_rows)
    print("\n--- TEST SET METRICS ---")
    print(metrics_df.to_string(index=False))

    # --- save (natural units) ---
    preds_df = pd.DataFrame(test_preds_nat, columns=[v + "_pred" for v in FOR_ATTRS])
    obs_df   = pd.DataFrame(ys_test_nat,   columns=FOR_ATTRS)
    out_df   = pd.concat([df_test[["plot_id"]].reset_index(drop=True),
                           obs_df, preds_df], axis=1)
    out_df.to_csv(os.path.join(pred_dir, f"test_predictions{array_tag}.csv"),
                  sep=";", index=False, float_format="%.3f")
    metrics_df.to_csv(os.path.join(pred_dir, f"test_metrics{array_tag}.csv"),
                      sep=";", index=False, float_format="%.3f")
    print(f"Saved predictions and metrics to {pred_dir}")


# =============================================================================
# Entry point
# =============================================================================

def main():
    if "--selftest" in sys.argv:
        selftest()
        return
    if "--dryrun" in sys.argv:
        dev = sys.argv[sys.argv.index("--dryrun_device") + 1] if "--dryrun_device" in sys.argv else "cpu"
        bs  = int(sys.argv[sys.argv.index("--bs") + 1]) if "--bs" in sys.argv else 1
        dryrun(bs, dev)
        return
    args = parse_args()
    print(args, flush=True)

    if args.only_eval:
        if args.best_path is None or args.test_csv is None:
            raise SystemExit("--only_eval requires --best_path and --test_csv")
        # reconstruct group dir from job_id and dataset letter
        ds_letter_tag = _dataset_letter(args.train_csv)
        id_tag        = f"_{args.job_id}" if args.job_id else ""
        pred_dir = os.path.join("runs",
                                f"{args.mode}_train{ds_letter_tag}{id_tag}",
                                "predictions")
        os.makedirs(pred_dir, exist_ok=True)
        array_tag = f"_{args.array_id}" if args.array_id else ""
        evaluate_test(args, args.best_path, pred_dir, array_tag)
    else:
        best_path, pred_dir, array_tag = train(args)
        if args.test_csv:
            evaluate_test(args, best_path, pred_dir, array_tag)


if __name__ == "__main__":
    main()
