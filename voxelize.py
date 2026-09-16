#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Author: Andras Balazs
Affiliation: Natural Resources Institute Finland (Luke)
Email: andras.balazs@luke.fi
Date: 2026

voxelize.py  —  Pre-voxelize ALS plots for dense and sparse IV3 training.

Run from the working directory that contains:
    ALS/sp/           *.las files named <plotID>.las (height already normalised)
    field_data/A.csv  columns: kaid, v, vma, vku, vle, x, y  (Äänekoski)
    field_data/M.csv  columns: kaid, v, vma, vku, vle, x, y  (Mikkeli)

Outputs (per dataset area, voxel size encoded as integer cm):
    voxels/A_dense_30cm.npz  keys: voxels (N,60,60,120,1) uint16, plot_ids (N,) int32
    voxels/A_plot_ids.npy    shape (N,)  int32  (shared across voxel sizes)
    voxels/A_sparse_30cm.npz keys: coords (total_occ,3) int16, counts (total_occ,) uint16,
                                   offsets (N+1,) int64, plot_ids (N,) int32
    voxels/M_dense_30cm.npz  (same layout)
    voxels/M_plot_ids.npy
    voxels/M_sparse_30cm.npz

The offsets array is a standard CSR row pointer:
    plot i occupies coords[offsets[i] : offsets[i+1]]

Grid specification (30 cm voxels, 18 m × 18 m × 36 m plot volume):
    X: 60 cells  [-9 m, +9 m) around plot centre
    Y: 60 cells  [-9 m, +9 m) around plot centre
    Z:120 cells  [ 0 m, 36 m)

Usage:
    python voxelize.py [--voxel_size 0.30] [--z_max 36.0]
                       [--las_dir ALS/sp] [--out_dir voxels]
                       [--datasets A M]
"""

import os
import argparse
import numpy as np
import pandas as pd
import laspy


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Voxelize ALS plots for IV3 training")
    p.add_argument("--voxel_size", type=float, default=0.30,
                   help="Voxel edge length in metres (default: 0.30)")
    p.add_argument("--z_max",      type=float, default=36.0,
                   help="Upper height limit in metres (default: 36.0)")
    p.add_argument("--las_dir",    default="ALS/sp",
                   help="Directory containing .las files (default: ALS/sp)")
    p.add_argument("--out_dir",    default="voxels",
                   help="Output directory (default: voxels)")
    p.add_argument("--datasets",   nargs="+", default=["A", "M"],
                   help="Dataset letters matching field_data/<letter>.csv (default: A M)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Core voxelizer — one plot at a time
# ---------------------------------------------------------------------------

def voxelize_plot(las_path: str,
                  cx: float, cy: float,
                  voxel_size: float,
                  nx: int, ny: int, nz: int,
                  z_max: float):
    """
    Load one LAS file and voxelize its returns onto a fixed grid centred at (cx, cy).

    Grid occupies:
        X: [cx - nx/2 * voxel_size,  cx + nx/2 * voxel_size)
        Y: [cy - ny/2 * voxel_size,  cy + ny/2 * voxel_size)
        Z: [0, z_max)

    Returns
    -------
    dense  : np.ndarray  shape (nx, ny, nz, 1)  dtype uint16
    coords : np.ndarray  shape (M, 3)            dtype int16   (occupied voxels only)
    counts : np.ndarray  shape (M,)              dtype uint16
    """
    las   = laspy.read(las_path)
    pts_x = np.asarray(las.x,          dtype=np.float32)
    pts_y = np.asarray(las.y,          dtype=np.float32)
    pts_z = np.asarray(las.NormHeight, dtype=np.float32)

    # clip Z to [0, z_max)
    mask  = (pts_z >= 0.0) & (pts_z < z_max)
    pts_x = pts_x[mask];  pts_y = pts_y[mask];  pts_z = pts_z[mask]

    # translate so grid origin is at (cx - nx/2 * vs, cy - ny/2 * vs, 0)
    x_origin = cx - (nx / 2.0) * voxel_size
    y_origin = cy - (ny / 2.0) * voxel_size

    ix = np.floor((pts_x - x_origin) / voxel_size).astype(np.int32)
    iy = np.floor((pts_y - y_origin) / voxel_size).astype(np.int32)
    iz = np.floor( pts_z             / voxel_size).astype(np.int32)

    inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
    ix = ix[inside];  iy = iy[inside];  iz = iz[inside]

    linear      = ix * (ny * nz) + iy * nz + iz
    flat_counts = np.bincount(linear, minlength=nx * ny * nz).astype(np.uint16)

    dense        = flat_counts.reshape(nx, ny, nz, 1)

    occ_linear   = np.flatnonzero(flat_counts)
    occ_counts   = flat_counts[occ_linear].astype(np.uint16)
    occ_ix       = (occ_linear // (ny * nz)).astype(np.int16)
    occ_iy       = ((occ_linear % (ny * nz)) // nz).astype(np.int16)
    occ_iz       = (occ_linear % nz).astype(np.int16)
    coords       = np.stack([occ_ix, occ_iy, occ_iz], axis=1)   # (M, 3)

    return dense, coords, occ_counts


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args  = parse_args()
    vs    = args.voxel_size
    z_max = args.z_max
    nx    = round(18.0 / vs)    # 60 at 30 cm
    ny    = round(18.0 / vs)    # 60 at 30 cm
    nz    = round(z_max / vs)   # 120 at 30 cm

    cm_tag = str(round(vs * 100))    # e.g. 0.30 -> "30", 0.20 -> "20"
    print(f"Grid: {nx} x {ny} x {nz}  voxel_size={vs} m  z_max={z_max} m  tag={cm_tag}cm")

    os.makedirs(args.out_dir, exist_ok=True)

    for ds_letter in args.datasets:
        csv_path = os.path.join("field_data", f"{ds_letter}.csv")
        if not os.path.exists(csv_path):
            print(f"[{ds_letter}] CSV not found: {csv_path}  — skipping")
            continue

        df = pd.read_csv(csv_path).rename(columns={"kaid": "plot_id"})
        required = {"plot_id", "v", "vma", "vku", "vle", "x", "y"}
        missing  = required - set(df.columns)
        if missing:
            raise ValueError(f"[{ds_letter}] CSV missing columns: {missing}")

        # accumulators
        all_dense    = []   # list of (nx, ny, nz, 1) uint16 arrays
        all_coords   = []   # list of (M_i, 3) int16 arrays
        all_counts   = []   # list of (M_i,)  uint16 arrays
        all_plot_ids = []   # list of int
        offsets      = [0]  # CSR row pointer; len = n_plots + 1 when done

        n_ok = n_miss = n_empty = 0

        for _, row in df.iterrows():
            plot_id  = int(row["plot_id"])
            las_path = os.path.join(args.las_dir, f"{plot_id}.las")

            if not os.path.exists(las_path):
                print(f"  [{ds_letter}] LAS not found for plot {plot_id} — skipping")
                n_miss += 1
                continue

            try:
                dense, coords, counts = voxelize_plot(
                    las_path, float(row["x"]), float(row["y"]),
                    vs, nx, ny, nz, z_max)
            except Exception as e:
                print(f"  [{ds_letter}] plot {plot_id}: error — {e}")
                n_miss += 1
                continue

            if counts.shape[0] == 0:
                print(f"  [{ds_letter}] plot {plot_id}: no points inside grid — skipping")
                n_empty += 1
                continue

            all_dense.append(dense)
            all_coords.append(coords)
            all_counts.append(counts)
            all_plot_ids.append(plot_id)
            offsets.append(offsets[-1] + counts.shape[0])
            n_ok += 1

        if n_ok == 0:
            print(f"[{ds_letter}] no valid plots — nothing written")
            continue

        # --- stack and save dense array ---
        dense_arr   = np.stack(all_dense,    axis=0)           # (N, nx, ny, nz, 1)
        plot_ids_arr = np.array(all_plot_ids, dtype=np.int32)  # (N,)

        dense_path   = os.path.join(args.out_dir, f"{ds_letter}_dense_{cm_tag}cm.npz")
        ids_path     = os.path.join(args.out_dir, f"{ds_letter}_plot_ids.npy")
        np.savez_compressed(dense_path, voxels=dense_arr, plot_ids=plot_ids_arr)
        np.save(ids_path, plot_ids_arr)

        # --- concatenate and save sparse arrays ---
        coords_cat = np.concatenate(all_coords, axis=0)        # (total_occ, 3)
        counts_cat = np.concatenate(all_counts, axis=0)        # (total_occ,)
        offsets_arr = np.array(offsets, dtype=np.int64)        # (N+1,)

        sparse_path = os.path.join(args.out_dir, f"{ds_letter}_sparse_{cm_tag}cm.npz")
        np.savez_compressed(sparse_path,
                            coords=coords_cat,
                            counts=counts_cat,
                            offsets=offsets_arr,
                            plot_ids=plot_ids_arr)

        print(f"[{ds_letter}] {n_ok} plots  |  dense {dense_arr.shape}  "
              f"|  sparse {coords_cat.shape[0]:,} occupied voxels  "
              f"|  {n_miss} LAS missing  |  {n_empty} empty grids")
        print(f"  → {dense_path}")
        print(f"  → {ids_path}")
        print(f"  → {sparse_path}")

    print("Voxelization complete.")


if __name__ == "__main__":
    main()
