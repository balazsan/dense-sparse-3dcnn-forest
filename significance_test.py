#!/usr/bin/env python3
"""
significance_test.py
====================
Statistical significance testing of model RMSE and bias differences
against the Dense baseline, following Balazs et al. (2025).

For each variable and metric (RMSE, bias):
  1. Shapiro-Wilk normality test on Dense and comparison model values
  2. If both normal: Levene's test for variance homogeneity
     - Homogeneous variances: Student's t-test
     - Inhomogeneous variances: Welch's t-test
  3. If either non-normal: Mann-Whitney U test
  4. Significance threshold: p < 0.05

Usage:
    python significance_test.py
    (run from the sparseIV3 working directory)
"""

import os
import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DIRECTIONS = {
    'trainA': {  # A->M: trained on Aänekoski, tested on Mikkeli
        'Dense':        'runs/dense_trainA_30cm_158525',
        'Sparse':       'runs/_lrp5/sparse_trainA_30cm_6823607',
        'Sparse Tuned': 'runs/_lrp5/sparset_trainA_30cm_499493',
        'ME Vox':       'runs/minkowski_trainA_30cm_10000',
        'ME PC':        'runs/minkowski_pc_trainA_30cm_583195',
    },
    'trainM': {  # M->A: trained on Mikkeli, tested on Äänekoski
        'Dense':        'runs/dense_trainM_30cm_157294',
        'Sparse':       'runs/_lrp5/sparse_trainM_30cm_6823573',
        'Sparse Tuned': 'runs/_lrp5/sparset_trainM_30cm_140541',
        'ME Vox':       'runs/minkowski_trainM_30cm_10000',
        'ME PC':        'runs/minkowski_pc_trainM_30cm_10000',
    },
}

N_RUNS = 10
VARS   = ['V_tot', 'H', 'D', 'V_pine', 'V_spruce', 'V_decid']
ALPHA  = 0.05

# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def load_runs(run_dir, n_runs=N_RUNS):
    """Load RMSE and bias from test_metrics_{i}.csv files."""
    data = {v: {'rmse': [], 'bias': []} for v in VARS}
    for i in range(1, n_runs + 1):
        path = os.path.join(run_dir, 'predictions', f'test_metrics_{i}.csv')
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found: {path}")
        df = pd.read_csv(path, sep=';')
        df['variable'] = df['variable'].str.strip()
        for v in VARS:
            row = df[df['variable'] == v]
            if row.empty:
                raise ValueError(f"Variable {v} not found in {path}")
            data[v]['rmse'].append(float(row['rmse'].values[0]))
            data[v]['bias'].append(float(row['bias'].values[0]))
    for v in VARS:
        data[v]['rmse'] = np.array(data[v]['rmse'])
        data[v]['bias'] = np.array(data[v]['bias'])
    return data


# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------

def run_test(x, y, alpha=ALPHA):
    """
    Compare x (Dense) vs y (other model).
    Returns (test_name, p_value, significant).
    """
    _, px = stats.shapiro(x)
    _, py = stats.shapiro(y)
    both_normal = (px > alpha) and (py > alpha)

    if both_normal:
        _, p_levene = stats.levene(x, y)
        if p_levene > alpha:
            _, p = stats.ttest_ind(x, y)
            test = 't'
        else:
            _, p = stats.ttest_ind(x, y, equal_var=False)
            test = 'W'
    else:
        _, p = stats.mannwhitneyu(x, y, alternative='two-sided')
        test = 'MW'

    return test, p, p < alpha


def sig_symbol(p):
    if p < 0.001:
        return '***'
    elif p < 0.01:
        return '**'
    elif p < 0.05:
        return '*'
    else:
        return 'ns'


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    models_compare = ['Sparse', 'Sparse Tuned', 'ME Vox', 'ME PC']
    metrics = ['rmse', 'bias']

    for direction, paths in DIRECTIONS.items():
        dir_label = 'M->A' if direction == 'trainM' else 'A->M'
        print(f"\n{'='*80}")
        print(f"  Direction: {dir_label}  ({direction})")
        print(f"{'='*80}")

        try:
            dense_data = load_runs(paths['Dense'])
        except FileNotFoundError as e:
            print(f"  ERROR loading Dense: {e}")
            continue

        for metric in metrics:
            print(f"\n  Metric: {metric.upper()}")
            header = f"  {'Variable':<12}"
            subhdr = f"  {'':<12}"
            for m in models_compare:
                header += f"  {m:>18}"
                subhdr += f"  {'test':>6}{'p':>7}{'sig':>5}"
            print(header)
            print(subhdr)
            print("  " + "-" * (12 + 20 * len(models_compare)))

            for var in VARS:
                row = f"  {var:<12}"
                for model in models_compare:
                    try:
                        other_data = load_runs(paths[model])
                        test, p, _ = run_test(
                            dense_data[var][metric],
                            other_data[var][metric])
                        row += f"  {test:>6}{p:>7.3f}{sig_symbol(p):>5}"
                    except FileNotFoundError as e:
                        row += f"  {'N/A':>18}"
                        print(f"    WARNING: {e}")
                print(row)

        # LaTeX summary table
        print(f"\n  Significance symbols for RMSE (vs Dense) -- LaTeX:")
        print(f"  {'Variable':<12}" + "".join(f"  {m:>14}" for m in models_compare))
        for var in VARS:
            row = f"  {var:<12}"
            for model in models_compare:
                try:
                    other_data = load_runs(paths[model])
                    _, p, _ = run_test(
                        dense_data[var]['rmse'],
                        other_data[var]['rmse'])
                    row += f"  {sig_symbol(p):>14}"
                except FileNotFoundError:
                    row += f"  {'N/A':>14}"
            print(row)

        print(f"\n  Significance symbols for Bias (vs Dense) -- LaTeX:")
        print(f"  {'Variable':<12}" + "".join(f"  {m:>14}" for m in models_compare))
        for var in VARS:
            row = f"  {var:<12}"
            for model in models_compare:
                try:
                    other_data = load_runs(paths[model])
                    _, p, _ = run_test(
                        dense_data[var]['bias'],
                        other_data[var]['bias'])
                    row += f"  {sig_symbol(p):>14}"
                except FileNotFoundError:
                    row += f"  {'N/A':>14}"
            print(row)


if __name__ == '__main__':
    main()
