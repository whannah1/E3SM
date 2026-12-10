#!/usr/bin/env python3
"""
Monte Carlo calibration and power study for the RCS sampling designs.

This is a standalone study, not a test. It uses the same correction code as rcs_stats but
vectorized versions of K-S and Welch's t, so thousands of families can be simulated quickly.

Model of one seasonal family: every (variable, season, region) sample is one value per member.
Within a season, all samples of a member share a common factor with correlation rho, so the
sub-tests are positively dependent the way real fields are (a warm member is warm in many
variables at once). Values are in units of the member-to-member standard deviation.

Run:  python rcs_power_study.py [--reps 400]
"""

import argparse
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rcs_stats  # noqa: E402  pylint: disable=wrong-import-position

N_VARS = 78
N_SEASONS = 2
N_REGIONS = 6
METHODS = ("bonferroni", "fdr", "by")


# --------------------------------------------------------------------------------------------------
# Vectorized two-sample tests
# --------------------------------------------------------------------------------------------------
def ks_lookup(n):
    """Exact two-sided K-S p-value for equal sample sizes n, indexed by k = n * D."""
    pvals = np.ones(n + 1)
    a = np.arange(n, dtype=float)
    for k in range(1, n + 1):
        pvals[k] = stats.ks_2samp(a, a + k - 0.5, method="exact").pvalue
    return pvals


def ks_pvalues(x, y, lookup):
    """Row-wise K-S p-values for x, y of shape (rows, n) with equal n."""
    n = x.shape[1]
    z = np.concatenate([x, y], axis=1)
    order = np.argsort(z, axis=1)
    steps = np.where(order < n, 1, -1)
    k = np.abs(np.cumsum(steps, axis=1)).max(axis=1)
    return lookup[k]


def t_pvalues(x, y):
    return stats.ttest_ind(x, y, axis=1, equal_var=False).pvalue


# --------------------------------------------------------------------------------------------------
# Family simulation
# --------------------------------------------------------------------------------------------------
def draw_family(rng, n_mem, rho):
    """Return (n_samples, n_mem) values for one ensemble with a shared member factor per season."""
    per_season = N_VARS * N_REGIONS
    out = np.empty((N_SEASONS * per_season, n_mem))
    for s in range(N_SEASONS):
        factor = rng.normal(size=n_mem)
        noise = rng.normal(size=(per_season, n_mem))
        out[s * per_season:(s + 1) * per_season] = np.sqrt(rho) * factor + np.sqrt(1 - rho) * noise
    return out


def family_rejects(x, y, lookup, alpha, tests=("ks", "ttest")):
    """Return {method: any rejection in the family} for one replicate."""
    pv = []
    if "ks" in tests:
        pv.append(ks_pvalues(x, y, lookup))
    if "ttest" in tests:
        pv.append(t_pvalues(x, y))
    pv = np.concatenate(pv)
    return {m: bool(np.any(rcs_stats.adjust_pvalues(pv, m) <= alpha)) for m in METHODS}


# pylint: disable=too-many-arguments, too-many-positional-arguments
def rejection_rate(rng, reps, n_mem, rho, alpha, shift_rows=None, delta=0.0, lookup=None):
    counts = dict.fromkeys(METHODS, 0)
    for _ in range(reps):
        x = draw_family(rng, n_mem, rho)
        y = draw_family(rng, n_mem, rho)
        if shift_rows is not None:
            x[shift_rows] += delta
        for m, r in family_rejects(x, y, lookup, alpha).items():
            counts[m] += r
    return {m: counts[m] / reps for m in METHODS}


# --------------------------------------------------------------------------------------------------
# Legacy pooled design: one variable, member x month pooled sample
# --------------------------------------------------------------------------------------------------
def pooled_power(rng, reps, n_mem, n_months, amp, delta, alpha, n_vars=N_VARS):
    """
    Power of the legacy design to see a shift delta in one variable.

    Monthly values are amp * seasonal cycle + N(0, 1). The same seasonal cycle is present in both
    ensembles, so it widens the pooled distribution without being a difference. One K-S test per
    variable, Bonferroni over n_vars.
    """
    lookup = ks_lookup(n_mem * n_months)
    cycle = amp * np.sqrt(2) * np.sin(2 * np.pi * (np.arange(n_months) + 0.5) / n_months)
    hits = 0
    for _ in range(reps):
        x = (cycle + rng.normal(size=(n_mem, n_months)) + delta).ravel()[None, :]
        y = (cycle + rng.normal(size=(n_mem, n_months))).ravel()[None, :]
        hits += ks_pvalues(x, y, lookup)[0] < alpha / n_vars
    return hits / reps


# --------------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reps", type=int, default=400)
    parser.add_argument("--n_mem", type=int, default=32)
    parser.add_argument("--rho", type=float, default=0.3)
    parser.add_argument("--alpha", type=float, default=0.01)
    args = parser.parse_args()

    rng = np.random.default_rng(20261210)
    lookup = ks_lookup(args.n_mem)
    n_samples = N_SEASONS * N_VARS * N_REGIONS
    print(f"Family: {N_VARS} vars x {N_SEASONS} seasons x {N_REGIONS} regions x 2 tests "
          f"= {2 * n_samples} sub-tests; n_mem={args.n_mem}, rho={args.rho}, "
          f"alpha={args.alpha}, reps={args.reps}\n")

    # --------------------------------------------------------------------------
    # False alarm rate under H0
    # --------------------------------------------------------------------------
    h0 = {}
    for rho in (0.0, args.rho, 0.8):
        h0[rho] = rejection_rate(rng, args.reps, args.n_mem, rho, args.alpha, lookup=lookup)
    print("False-alarm rate (P(FAIL) when nothing changed)")
    print("| rho | " + " | ".join(METHODS) + " |")
    print("|---|" + "---|" * len(METHODS))
    for rho, r in h0.items():
        print(f"| {rho} | " + " | ".join(f"{r[m]:.3f}" for m in METHODS) + " |")

    # --------------------------------------------------------------------------
    # Power for three kinds of change
    # --------------------------------------------------------------------------
    one_region = [0]
    one_var_all = [s * N_VARS * N_REGIONS + r for s in range(N_SEASONS) for r in range(N_REGIONS)]
    diffuse = list(range(0, n_samples, 20))
    scenarios = [
        ("one var, one region, one season", one_region, (0.8, 1.0, 1.2, 1.5)),
        ("one var, all regions, both seasons", one_var_all, (0.6, 0.8, 1.0, 1.2)),
        (f"{len(diffuse)} samples (5%) shifted", diffuse, (0.4, 0.6, 0.8, 1.0)),
    ]
    for label, rows, deltas in scenarios:
        print(f"\nPower, shift in {label} (delta in member-to-member sd)")
        print("| delta | " + " | ".join(METHODS) + " |")
        print("|---|" + "---|" * len(METHODS))
        for d in deltas:
            r = rejection_rate(rng, max(args.reps // 2, 100), args.n_mem, args.rho, args.alpha,
                               shift_rows=rows, delta=d, lookup=lookup)
            print(f"| {d} | " + " | ".join(f"{r[m]:.2f}" for m in METHODS) + " |")

    # --------------------------------------------------------------------------
    # Legacy pooled design vs seasonal design for a shift in one variable's global mean
    # --------------------------------------------------------------------------
    print("\nLegacy pooled (16 members x 12 months, K-S, Bonferroni over 78 vars) vs seasonal "
          "(32 members x 2 seasons, global sample only shifted, FDR over full family)")
    print("Seasonal-cycle amplitude A is in units of the month-to-month member sd.")
    print("| delta | pooled A=0 | pooled A=3 | pooled A=10 | seasonal |")
    print("|---|---|---|---|---|")
    global_rows = [s * N_VARS * N_REGIONS for s in range(N_SEASONS)]
    reps = max(args.reps // 2, 100)
    for d in (0.3, 0.5, 0.8, 1.0):
        pooled = [pooled_power(rng, reps, 16, 12, a, d, args.alpha) for a in (0, 3, 10)]
        seasonal = rejection_rate(rng, reps, args.n_mem, args.rho, args.alpha,
                                  shift_rows=global_rows, delta=d, lookup=lookup)["fdr"]
        print(f"| {d} | " + " | ".join(f"{p:.2f}" for p in pooled) + f" | {seasonal:.2f} |")


if __name__ == "__main__":
    main()
