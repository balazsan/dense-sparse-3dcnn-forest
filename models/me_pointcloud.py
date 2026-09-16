"""
me_pointcloud.py
================
MinkowskiEngine-based SE-ResNet50 operating on raw point clouds from LAS files.

Companion to oehmcke_minkowski.py (voxelized input). This module provides:
  - PointCloudDataset: loads LAS files by kaid, extracts 1 feature per point
  - pc_collate: collates variable-length point clouds into ME.SparseTensor batches
  - OehmckeMinkowskiPC: ME SE-ResNet50 with in_channels=1, identical heads to
    the voxel version

Feature per point (1 channel):
  1. NormHeight / 36.0          — normalised height above ground

  Note: Only NormHeight is used to ensure a fair comparison with the
  voxelized pipeline (oehmcke_minkowski.py, SparseIV3, DenseIV3) which
  also uses a single height-based feature. Return number and number of
  returns were tested as additional features but excluded to keep the
  comparison clean.

Coordinates fed to ME: (X_centred, Y_centred, NormHeight) quantised to integer
voxels at resolution `pc_voxel_size` metres. At pc_voxel_size=0.3 this is
equivalent to the pre-voxelized 30cm pipeline but built on-the-fly from raw
points. At finer resolutions (e.g. 0.1m) it captures structural detail beyond
what is available in the pre-voxelized NPZ files.

The train/val split is identical to the voxel pipeline (split_seed=42, 15%,
stratified by V_tot quantile × dominant species).

Usage in train.py:
    --mode minkowski_pc
    --als_dir input_data/ALS/sp
    --pc_voxel_size 0.3    # quantisation resolution in metres (default 0.3m)
    --pc_max_points 4096   # subsample threshold (default 4096)
"""

import os
import math
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import MinkowskiEngine as ME


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_POINTS    = 4096    # subsample plots with more points than this
PC_VOXEL_SIZE = 0.1     # quantisation resolution in metres
MAX_NORM_H    = 36.0    # normalisation reference for NormHeight


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class PointCloudDataset(Dataset):
    """
    Loads raw LAS point clouds for forest plot regression.

    Each item returns:
        ((coords, feats), y)
        coords : torch.IntTensor   (N, 3)  quantised (X, Y, Z) voxel indices
        feats  : torch.FloatTensor (N, 3)  [NormH/36, ret/nret, nret]
        y      : torch.FloatTensor (6,)    [V_tot, H, D, V_pine, V_spruce, V_decid]
    """

    def __init__(self, plot_ids: pd.Series, ys: np.ndarray,
                 als_dir: str, voxel_size: float = PC_VOXEL_SIZE,
                 max_points: int = MAX_POINTS, binvox: bool = True):
        self.plot_ids   = plot_ids.values
        self.ys         = ys.astype(np.float32)
        self.als_dir    = als_dir
        self.voxel_size = voxel_size
        self.max_points = max_points
        self.binvox     = binvox   # kept for API compatibility, not used here

    def __len__(self):
        return len(self.plot_ids)

    def __getitem__(self, idx):
        kaid    = self.plot_ids[idx]
        las_path = os.path.join(self.als_dir, f"{kaid}.las")
        coords, feats = load_las_features(las_path,
                                           self.voxel_size,
                                           self.max_points)
        y = torch.from_numpy(self.ys[idx])
        return (coords, feats), y


def load_las_features(las_path: str,
                      voxel_size: float = PC_VOXEL_SIZE,
                      max_points: int = MAX_POINTS):
    """
    Load a LAS file and extract ME-ready sparse voxel coordinates + features.

    Returns
    -------
    coords : torch.IntTensor   (N, 3)  integer voxel indices (X, Y, NormH)
    feats  : torch.FloatTensor (N, 3)  [NormH/36, ret/nret, nret]
    """
    import laspy
    las = laspy.read(las_path)

    norm_h  = np.array(las.NormHeight,        dtype=np.float32)
    ret_n   = np.array(las.return_number,     dtype=np.float32)
    n_ret   = np.array(las.number_of_returns, dtype=np.float32)
    x_raw   = np.array(las.X,                 dtype=np.float64) * las.header.scale[0] + las.header.offset[0]
    y_raw   = np.array(las.Y,                 dtype=np.float64) * las.header.scale[1] + las.header.offset[1]

    # filter out ground points and below-ground noise
    valid = norm_h >= 0.0
    norm_h = norm_h[valid]; ret_n = ret_n[valid]; n_ret = n_ret[valid]
    x_raw  = x_raw[valid];  y_raw = y_raw[valid]

    n_pts = len(norm_h)
    if n_pts == 0:
        # fallback: single zero point
        coords = torch.zeros(1, 3, dtype=torch.int32)
        feats  = torch.zeros(1, 3, dtype=torch.float32)
        return coords, feats

    # random subsample if too many points
    if n_pts > max_points:
        idx = np.random.choice(n_pts, max_points, replace=False)
        norm_h = norm_h[idx]; ret_n = ret_n[idx]; n_ret = n_ret[idx]
        x_raw  = x_raw[idx];  y_raw = y_raw[idx]

    # centre XY on plot centroid
    x_c = x_raw - x_raw.mean()
    y_c = y_raw - y_raw.mean()

    # quantise to integer voxel indices
    xi = np.floor(x_c    / voxel_size).astype(np.int32)
    yi = np.floor(y_c    / voxel_size).astype(np.int32)
    zi = np.floor(norm_h / voxel_size).astype(np.int32)
    zi = np.clip(zi, 0, None)   # no negative height voxels

    # shift to non-negative indices
    xi -= xi.min()
    yi -= yi.min()

    coords = torch.from_numpy(
        np.stack([xi, yi, zi], axis=1).astype(np.int32))   # (N, 3)

    # 3 features per point
    # Single feature: NormHeight normalised — matches voxelized pipeline
    f1 = norm_h / MAX_NORM_H

    feats = torch.from_numpy(
        f1[:, np.newaxis].astype(np.float32))  # (N, 1)

    return coords, feats


# ---------------------------------------------------------------------------
# Collate function
# ---------------------------------------------------------------------------

def pc_collate(batch):
    """
    Collate variable-length point clouds into a batched ME SparseTensor.
    Prepends batch index as coordinate column 0: (N, 3) → (N, 4) [b,x,y,z].
    Returns ((coords, feats), ys) — same format as sparse_collate so the
    minkowski_pc training branch can build ME.SparseTensor from (coords, feats).
    """
    xy_list, y_list = zip(*batch)
    coords_list, feats_list = zip(*xy_list)

    batched_coords = []
    batched_feats  = []
    for b, (c, f) in enumerate(zip(coords_list, feats_list)):
        batch_col = torch.full((c.shape[0], 1), b, dtype=torch.int32)
        batched_coords.append(torch.cat([batch_col, c], dim=1))  # (N, 4)
        batched_feats.append(f)

    coords = torch.cat(batched_coords, dim=0)   # (total_pts, 4) [b,x,y,z]
    feats  = torch.cat(batched_feats,  dim=0)   # (total_pts, 3)
    ys     = torch.stack(y_list, dim=0)         # (B, 6)

    return (coords, feats), ys

# ---------------------------------------------------------------------------
# Model — identical to OehmckeMinkowskiSENet50 but with in_channels=3
# ---------------------------------------------------------------------------

# Import the backbone building blocks from oehmcke_minkowski
from .oehmcke_minkowski import (SEBottleneck, ConvNormActivation,
                                ACTIVATIONS, GLOBAL_POOL,
                                MinkowskiLayerNorm)
from functools import partial
import torch.nn as nn
import torch.nn.functional as F


class OehmckeMinkowskiPC(nn.Module):
    """
    Oehmcke SE-ResNet50 operating on raw point clouds (in_channels=1).

    Input:  ME.SparseTensor  coords (B,X,Y,Z)  feats (N, 1)
    Output: (B, 6)  [V_tot, H, D, V_pine, V_spruce, V_decid]

    Uses NormHeight only as feature — same as voxelized pipeline.
    Identical architecture to OehmckeMinkowskiSENet50 except built from
    raw point cloud coordinates rather than pre-voxelized NPZ files.
    """

    def __init__(self, in_channels=1, activation="relu", D=3,
                 first_stride=2, bn_momentum=0.1, norm_type="bn",
                 global_pool="mean", bias=True, dropout=0.0, drop_path=0.0):
        super().__init__()

        act_fn = ACTIVATIONS[activation]()
        if norm_type == "bn":
            norm_layer = partial(ME.MinkowskiBatchNorm, momentum=bn_momentum)
        else:
            norm_layer = MinkowskiLayerNorm

        inplanes = 64
        self.stem = nn.Sequential(
            ConvNormActivation(
                in_channels, inplanes, kernel_size=7, stride=first_stride,
                D=D, bias=bias, activation_layer=act_fn, norm_layer=norm_layer),
            ME.MinkowskiMaxPooling(kernel_size=3, stride=2, dimension=D)
        )

        self.layer1, inplanes = self._make_layer(
            SEBottleneck, inplanes, 64,  3, stride=1, act_fn=act_fn,
            norm_layer=norm_layer, D=D, drop_path=drop_path, bias=bias)
        self.layer2, inplanes = self._make_layer(
            SEBottleneck, inplanes, 128, 4, stride=2, act_fn=act_fn,
            norm_layer=norm_layer, D=D, drop_path=drop_path, bias=bias)
        self.layer3, inplanes = self._make_layer(
            SEBottleneck, inplanes, 256, 6, stride=2, act_fn=act_fn,
            norm_layer=norm_layer, D=D, drop_path=drop_path, bias=bias)
        self.layer4, inplanes = self._make_layer(
            SEBottleneck, inplanes, 512, 3, stride=2, act_fn=act_fn,
            norm_layer=norm_layer, D=D, drop_path=drop_path, bias=bias)

        pool_cls = GLOBAL_POOL[global_pool]
        self.glob_avg = pool_cls()
        if dropout > 0:
            self.glob_avg = nn.Sequential(
                self.glob_avg, ME.MinkowskiDropout(dropout))

        feat_dim = inplanes  # 2048

        self.fc_v   = nn.Linear(feat_dim, 1)
        self.fc_h   = nn.Linear(feat_dim, 1)
        self.fc_d   = nn.Linear(feat_dim, 1)
        self.fc_vma = nn.Linear(feat_dim, 1)
        self.fc_vku = nn.Linear(feat_dim, 1)
        self.fc_vle = nn.Linear(feat_dim, 1)
        self._tau   = 1.0

        for fc in [self.fc_v, self.fc_h, self.fc_d,
                   self.fc_vma, self.fc_vku, self.fc_vle]:
            nn.init.trunc_normal_(fc.weight, std=0.05)
            nn.init.constant_(fc.bias, 0.1)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, ME.MinkowskiBatchNorm):
            nn.init.constant_(m.bn.weight, 1)
            nn.init.constant_(m.bn.bias,   0)
        if isinstance(m, ME.MinkowskiConvolution):
            nn.init.trunc_normal_(m.kernel, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    @staticmethod
    def _make_layer(block, inplanes, planes, n_blocks, stride, act_fn,
                    norm_layer, D, drop_path, bias):
        downsample = None
        if stride != 1 or inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                ME.MinkowskiConvolution(
                    inplanes, planes * block.expansion, kernel_size=1,
                    stride=stride, dimension=D, dilation=1, bias=bias),
                norm_layer(planes * block.expansion),
            )
        layers = [block(
            inplanes, planes, act_fn, norm_layer, stride=stride,
            downsample=downsample, dimension=D, drop_path=drop_path, bias=bias)]
        inplanes = planes * block.expansion
        for _ in range(1, n_blocks):
            layers.append(block(
                inplanes, planes, act_fn, norm_layer, stride=1,
                dimension=D, drop_path=drop_path, bias=bias))
        return nn.Sequential(*layers), inplanes

    def set_tau(self, tau: float):
        self._tau = float(tau)

    def forward(self, x: ME.SparseTensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        pooled = self.glob_avg(x).F   # (B, feat_dim)

        v_tot   = self.fc_v(pooled)
        h       = self.fc_h(pooled)
        d       = self.fc_d(pooled)
        logits  = torch.cat([self.fc_vma(pooled),
                              self.fc_vku(pooled),
                              self.fc_vle(pooled)], dim=1)
        props   = F.softmax(logits / self._tau, dim=1)
        v_spec  = props * v_tot
        return torch.cat([v_tot, h, d, v_spec], dim=1)  # (B, 6)
