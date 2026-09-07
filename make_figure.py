"""
Regenerate Figure 1: the sampling distribution of the estimated GPD shape
parameter under naive pooled vs. generation-aware estimation.

Previously the figure files were committed without the code that produced them,
so Figure 1 could not be reproduced from this repository. This script closes
that gap. It reuses the estimators in sim_heterogeneous_evt.py and repeats the
same 500-replication loop with the same seed (2026), so it recovers exactly the
same xi estimates the simulation reports.

    python3 make_figure.py

Writes xi_estimator_comparison.pdf and xi_estimator_comparison.png.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sim_heterogeneous_evt import (
    GENERATIONS,
    N_EXCEEDANCES,
    N_REPS,
    TRUE_XI,
    corrected_fit,
    naive_fit,
    sample_one_fleet,
)

C_NAIVE = "#D98880"   # muted red, as in the published figure
C_CORR = "#85A5C9"    # muted blue
INK = "#1a1a1a"


def collect():
    """Repeat the simulation loop with the module's own seed."""
    rng = np.random.default_rng(2026)
    naive_xi, corr_xi = [], []
    for _ in range(N_REPS):
        values, gens = sample_one_fleet(N_EXCEEDANCES, rng)
        naive_xi.append(naive_fit(values)[0])
        corr_xi.append(corrected_fit(values, gens)[0])
    return np.asarray(naive_xi), np.asarray(corr_xi)


def main():
    naive_xi, corr_xi = collect()
    print(f"naive   mean xi = {naive_xi.mean():.4f}")
    print(f"corrected mean xi = {corr_xi.mean():.4f}")
    print(f"(paper reports 0.0102 and 0.1490)")

    lo = min(naive_xi.min(), corr_xi.min())
    hi = max(naive_xi.max(), corr_xi.max())
    bins = np.linspace(lo - 0.02, hi + 0.02, 40)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(naive_xi, bins=bins, color=C_NAIVE, alpha=0.85,
            label="Naive pooled estimator")
    ax.hist(corr_xi, bins=bins, color=C_CORR, alpha=0.85,
            label="Generation-aware estimator")
    ax.axvline(TRUE_XI, color="black", linestyle="--", linewidth=1.5,
               label=rf"True $\xi$ = {TRUE_XI}")

    ax.set_title("Sampling distribution of GPD shape estimate\n"
                 "under naive vs. generation-aware pooling")
    ax.set_xlabel(r"Estimated shape parameter $\hat{\xi}$")
    ax.set_ylabel(f"Count across {N_REPS} replications")
    ax.legend(loc="upper right")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    fig.tight_layout()
    fig.savefig("xi_estimator_comparison.pdf", bbox_inches="tight")
    fig.savefig("xi_estimator_comparison.png", dpi=150, bbox_inches="tight")
    print("wrote xi_estimator_comparison.pdf and .png")

    n_gens = len(GENERATIONS)
    print(f"({n_gens}-generation fleet, {N_EXCEEDANCES} exceedances per replication)")


if __name__ == "__main__":
    main()
