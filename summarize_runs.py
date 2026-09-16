#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Author: Andras Balazs
Affiliation: Natural Resources Institute Finland (Luke)
Email: andras.balazs@luke.fi
Date: 2025

summarize_runs.py  —  Summarize test-set predictions across repeated IV3 runs.

Run from the working directory that contains the runs/ folder.

Input structure:
    runs/<group>/
        <group>_<task>_<timestamp>/
            predictions/
                test_predictions.csv   (semicolon-separated)

One .xlsx file is written per group to results_summary/, containing two tables:
    Table 1: RMSE and %RMSE (mean, min, max, SD per variable)
    Table 2: Bias, %Bias, R² (mean, min, max, SD per variable)

Usage:
    python summarize_runs.py                      # all groups in runs/
    python summarize_runs.py dense_trainM_*       # specific group(s)
    python summarize_runs.py --runs_dir /path/to/runs
"""

import os
import sys
import glob
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter


# ---------------------------------------------------------------------------
# Variables
# ---------------------------------------------------------------------------

VARIABLES = [
    ("V_tot",    "V_tot_pred",    "m³/ha"),
    ("H",        "H_pred",        "m"),
    ("D",        "D_pred",        "cm"),
    ("V_pine",   "V_pine_pred",   "m³/ha"),
    ("V_spruce", "V_spruce_pred", "m³/ha"),
    ("V_decid",  "V_decid_pred",  "m³/ha"),
]

STAT_LABELS = ["mean", "min", "max", "sd"]

# header colours
HDR_FILL_1 = "2E75B6"   # blue  — table 1 (RMSE)
HDR_FILL_2 = "70AD47"   # green — table 2 (bias / R²)
HDR_FONT   = "FFFFFF"   # white text


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(obs: np.ndarray, pred: np.ndarray) -> dict:
    mu        = obs.mean()
    rmse      = np.sqrt(np.mean((pred - obs) ** 2))
    bias      = np.mean(pred - obs)
    rel_rmse  = rmse / mu * 100.0 if mu > 0 else float("nan")
    rel_bias  = bias / mu * 100.0 if mu > 0 else float("nan")
    ss_res    = np.sum((obs - pred) ** 2)
    ss_tot    = np.sum((obs - obs.mean()) ** 2)
    r2        = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return dict(rmse=rmse, rel_rmse=rel_rmse,
                bias=bias, rel_bias=rel_bias, r2=r2)


# ---------------------------------------------------------------------------
# Collect per-run metrics for one group
# ---------------------------------------------------------------------------

def collect_group(group_dir: str):
    # New structure: runs/<group>/predictions/test_predictions_*.csv
    pred_files = sorted(glob.glob(
        os.path.join(group_dir, "predictions", "test_predictions_*.csv")))
    # Old structure: runs/<group>/*/predictions/test_predictions.csv
    if not pred_files:
        pred_files = sorted(glob.glob(
            os.path.join(group_dir, "*", "predictions", "test_predictions.csv")))
    if not pred_files:
        return None, 0

    run_metrics = {var: [] for var, _, _ in VARIABLES}

    for fpath in pred_files:
        try:
            df = pd.read_csv(fpath, sep=";")
        except Exception as e:
            print(f"    WARNING: could not read {fpath}: {e}")
            continue
        for obs_col, pred_col, _ in VARIABLES:
            if obs_col not in df.columns or pred_col not in df.columns:
                continue
            m = compute_metrics(df[obs_col].values.astype(float),
                                df[pred_col].values.astype(float))
            run_metrics[obs_col].append(m)

    return run_metrics, len(pred_files)


# ---------------------------------------------------------------------------
# xlsx writer
# ---------------------------------------------------------------------------

def _hdr_cell(ws, row, col, value, fill_hex):
    c = ws.cell(row=row, column=col, value=value)
    c.font      = Font(name="Arial", bold=True, color=HDR_FONT, size=10)
    c.fill      = PatternFill("solid", start_color=fill_hex)
    c.alignment = Alignment(horizontal="center", vertical="center")
    return c


def _data_cell(ws, row, col, value, fmt="0.00"):
    c = ws.cell(row=row, column=col, value=value)
    c.font         = Font(name="Arial", size=10)
    c.alignment    = Alignment(horizontal="right")
    c.number_format = fmt
    return c


def _label_cell(ws, row, col, value):
    c = ws.cell(row=row, column=col, value=value)
    c.font      = Font(name="Arial", bold=True, size=10)
    c.alignment = Alignment(horizontal="left", vertical="center")
    return c


def write_table(ws, start_row, run_metrics, n_runs,
                metrics, col_labels, fill_hex, title):
    """
    Write one summary table at start_row.

    metrics    : list of metric keys to include e.g. ["rmse", "rel_rmse"]
    col_labels : display labels matching metrics
    """
    # ── title row ──
    title_cell = ws.cell(row=start_row, column=1, value=title)
    title_cell.font = Font(name="Arial", bold=True, size=11)
    start_row += 1

    # ── column layout ──
    # col 1: Variable  col 2: Unit
    # then for each metric: mean / min / max / sd
    n_stat_cols = len(metrics) * len(STAT_LABELS)

    # ── metric group headers (merged) ──
    for mi, label in enumerate(col_labels):
        c_start = 3 + mi * len(STAT_LABELS)
        _hdr_cell(ws, start_row, c_start, label, fill_hex)
        if len(STAT_LABELS) > 1:
            ws.merge_cells(start_row=start_row, start_column=c_start,
                           end_row=start_row,
                           end_column=c_start + len(STAT_LABELS) - 1)
    _hdr_cell(ws, start_row, 1, "Variable", fill_hex)
    _hdr_cell(ws, start_row, 2, "Unit",     fill_hex)
    start_row += 1

    # ── stat sub-headers ──
    _hdr_cell(ws, start_row, 1, f"n={n_runs} runs", fill_hex)
    _hdr_cell(ws, start_row, 2, "",                  fill_hex)
    for mi in range(len(metrics)):
        for si, sl in enumerate(STAT_LABELS):
            _hdr_cell(ws, start_row, 3 + mi * len(STAT_LABELS) + si,
                      sl.capitalize(), fill_hex)
    start_row += 1

    # ── data rows ──
    for obs_col, _, unit in VARIABLES:
        data = run_metrics.get(obs_col, [])
        if not data:
            continue
        _label_cell(ws, start_row, 1, obs_col)
        _label_cell(ws, start_row, 2, unit)
        for mi, mk in enumerate(metrics):
            vals = np.array([d[mk] for d in data])
            stats = [vals.mean(), vals.min(), vals.max(), vals.std()]
            fmt   = "0.000" if mk == "r2" else "0.0" if "rel" in mk else "0.00"
            for si, sv in enumerate(stats):
                _data_cell(ws, start_row,
                           3 + mi * len(STAT_LABELS) + si,
                           round(float(sv), 3), fmt)
        start_row += 1

    # ── column widths ──
    ws.column_dimensions["A"].width = 12
    ws.column_dimensions["B"].width = 7
    for ci in range(3, 3 + n_stat_cols):
        ws.column_dimensions[get_column_letter(ci)].width = 8

    return start_row


def save_xlsx(group_name: str, run_metrics: dict, n_runs: int, out_dir: str):
    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"

    row = 1

    # ── Table 1: RMSE and %RMSE ──
    row = write_table(ws, row,
                      run_metrics, n_runs,
                      metrics=["rmse", "rel_rmse"],
                      col_labels=["RMSE", "%RMSE"],
                      fill_hex=HDR_FILL_1,
                      title="Table 1 — RMSE and relative RMSE")

    row += 2   # blank rows between tables

    # ── Table 2: Bias, %Bias, R² ──
    row = write_table(ws, row,
                      run_metrics, n_runs,
                      metrics=["bias", "rel_bias", "r2"],
                      col_labels=["Bias", "%Bias", "R²"],
                      fill_hex=HDR_FILL_2,
                      title="Table 2 — Bias, relative bias, and R²")

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{group_name}_summary.xlsx")
    wb.save(out_path)
    return out_path


# ---------------------------------------------------------------------------
# Screen print
# ---------------------------------------------------------------------------

def print_summary(group_name, run_metrics, n_runs):
    print(f"\n{'='*70}")
    print(f"  {group_name}  ({n_runs} runs)")
    print(f"{'='*70}")
    hdr = f"{'variable':>10}  {'unit':>6}  {'rmse_mean':>9}  {'rmse_sd':>7}  {'bias_mean':>9}  {'bias_sd':>7}  {'r2_mean':>7}"
    print(hdr)
    print("-" * len(hdr))
    for obs_col, _, unit in VARIABLES:
        data = run_metrics.get(obs_col, [])
        if not data:
            continue
        rmses  = np.array([d["rmse"]  for d in data])
        biases = np.array([d["bias"]  for d in data])
        r2s    = np.array([d["r2"]    for d in data])
        print(f"{obs_col:>10}  {unit:>6}  "
              f"{rmses.mean():>9.2f}  {rmses.std():>7.2f}  "
              f"{biases.mean():>9.2f}  {biases.std():>7.2f}  "
              f"{r2s.mean():>7.3f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Summarize IV3 test-set results across repeated runs")
    p.add_argument("groups", nargs="*",
                   help="Group folder names (default: all in --runs_dir)")
    p.add_argument("--runs_dir", default="runs",
                   help="Root runs directory (default: runs)")
    p.add_argument("--out_dir",  default="results_summary",
                   help="Output directory (default: results_summary)")
    return p.parse_args()


def main():
    args = parse_args()

    if args.groups:
        group_dirs = [os.path.join(args.runs_dir, g) for g in args.groups]
    else:
        group_dirs = sorted(d for d in glob.glob(os.path.join(args.runs_dir, "*"))
                            if os.path.isdir(d))

    if not group_dirs:
        print(f"No group folders found in {args.runs_dir}")
        sys.exit(1)

    print(f"Processing {len(group_dirs)} group(s)\n")

    for gdir in group_dirs:
        if not os.path.isdir(gdir):
            print(f"  [{gdir}] not a directory — skipping")
            continue
        name = Path(gdir).name
        run_metrics, n_runs = collect_group(gdir)
        if run_metrics is None:
            print(f"  [{name}] no prediction files found — skipping")
            continue
        print(f"  [{name}] {n_runs} runs")
        print_summary(name, run_metrics, n_runs)
        out_path = save_xlsx(name, run_metrics, n_runs, args.out_dir)
        print(f"  Saved → {out_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
