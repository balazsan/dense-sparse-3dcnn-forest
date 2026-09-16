#!/usr/bin/env python3
"""
Author: Andras Balazs
Affiliation: Natural Resources Institute Finland (Luke)
Email: andras.balazs@luke.fi
Date: 2026

las_density_stats.py
====================
Counts points per LAS file and computes basic statistics about point density.

Usage:
    python las_density_stats.py input_data/ALS/
    python las_density_stats.py input_data/ALS/ --plot_radius 9.0
    python las_density_stats.py input_data/ALS/ --csv input_data/field_data/M.csv
"""

import os
import sys
import argparse
import math
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="Point density statistics for LAS files")
    p.add_argument("las_dir", help="Directory containing .las files")
    p.add_argument("--plot_radius", type=float, default=9.0,
                   help="Plot radius in metres for density calculation (default: 9.0)")
    p.add_argument("--csv", default=None,
                   help="Optional field data CSV to filter by known plot IDs")
    p.add_argument("--n_returns", action="store_true",
                   help="Also report statistics on number of returns per pulse")
    return p.parse_args()


def main():
    args = parse_args()

    # Plot area in m²
    plot_area = math.pi * args.plot_radius ** 2
    print(f"Plot radius: {args.plot_radius} m  →  area: {plot_area:.1f} m²")
    print(f"Scanning LAS files in: {args.las_dir}\n")

    # Optional: filter by CSV plot IDs
    known_ids = None
    if args.csv:
        import pandas as pd
        df = pd.read_csv(args.csv)
        known_ids = set(df["kaid"].astype(str).values)
        print(f"Filtering to {len(known_ids)} plot IDs from {args.csv}\n")

    # Find all LAS files
    las_files = sorted([
        f for f in os.listdir(args.las_dir)
        if f.lower().endswith(".las")
    ])

    if known_ids:
        las_files = [f for f in las_files
                     if os.path.splitext(f)[0] in known_ids]

    print(f"Found {len(las_files)} LAS files\n")

    if not las_files:
        print("No LAS files found.")
        sys.exit(1)

    try:
        import laspy
    except ImportError:
        print("laspy not installed. Run: pip install laspy")
        sys.exit(1)

    n_points_list = []
    density_list  = []
    n_returns_list = []

    for i, fname in enumerate(las_files):
        path = os.path.join(args.las_dir, fname)
        try:
            las = laspy.read(path)
            n = len(las.x)
            density = n / plot_area
            n_points_list.append(n)
            density_list.append(density)

            if args.n_returns:
                nret = np.array(las.number_of_returns, dtype=np.float32)
                n_returns_list.append(nret.mean())

        except Exception as e:
            print(f"  Warning: could not read {fname}: {e}")
            continue

        if (i + 1) % 500 == 0:
            print(f"  Processed {i+1}/{len(las_files)} files...")

    n_points_arr = np.array(n_points_list)
    density_arr  = np.array(density_list)

    print(f"\n{'='*55}")
    print(f"  Point count statistics  (n={len(n_points_arr)} plots)")
    print(f"{'='*55}")
    print(f"  Mean points/plot  : {n_points_arr.mean():>10.1f}")
    print(f"  Std               : {n_points_arr.std():>10.1f}")
    print(f"  Min               : {n_points_arr.min():>10d}")
    print(f"  5th  percentile   : {np.percentile(n_points_arr, 5):>10.1f}")
    print(f"  25th percentile   : {np.percentile(n_points_arr, 25):>10.1f}")
    print(f"  Median            : {np.median(n_points_arr):>10.1f}")
    print(f"  75th percentile   : {np.percentile(n_points_arr, 75):>10.1f}")
    print(f"  95th percentile   : {np.percentile(n_points_arr, 95):>10.1f}")
    print(f"  Max               : {n_points_arr.max():>10d}")

    print(f"\n{'='*55}")
    print(f"  Point density statistics  (points/m²)")
    print(f"{'='*55}")
    print(f"  Mean density      : {density_arr.mean():>10.2f} p/m²")
    print(f"  Std               : {density_arr.std():>10.2f} p/m²")
    print(f"  Min               : {density_arr.min():>10.2f} p/m²")
    print(f"  Median            : {np.median(density_arr):>10.2f} p/m²")
    print(f"  Max               : {density_arr.max():>10.2f} p/m²")
    print(f"  Plots < 500 pts   : {(n_points_arr < 500).sum():>10d}")
    print(f"  Plots < 1000 pts  : {(n_points_arr < 1000).sum():>10d}")

    if args.n_returns and n_returns_list:
        nret_arr = np.array(n_returns_list)
        print(f"\n{'='*55}")
        print(f"  Mean number of returns per pulse (plot averages)")
        print(f"{'='*55}")
        print(f"  Mean              : {nret_arr.mean():>10.2f}")
        print(f"  Std               : {nret_arr.std():>10.2f}")
        print(f"  Min               : {nret_arr.min():>10.2f}")
        print(f"  Median            : {np.median(nret_arr):>10.2f}")
        print(f"  Max               : {nret_arr.max():>10.2f}")

        # Estimate pulse density
        avg_returns = nret_arr.mean()
        pulse_density = density_arr.mean() / avg_returns
        print(f"\n  Estimated pulse density: {pulse_density:.2f} pulses/m²")
        print(f"  (mean points/m² / mean returns/pulse = "
              f"{density_arr.mean():.2f} / {avg_returns:.2f})")


if __name__ == "__main__":
    main()
