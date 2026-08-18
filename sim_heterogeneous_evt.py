"""
Illustrative simulation: naive vs. generation-aware GPD tail estimation
under heterogeneous sensor-generation detection floors in an AV fleet.

This is a SYNTHETIC illustration of the estimator bias mechanism described
in the paper. It is not derived from real fleet data.

Model:
  - True near-miss severity exceedances over a baseline reference threshold
    u0 follow a Generalized Pareto Distribution (GPD) with shape xi and
    scale sigma (standard EVT peak-over-threshold assumption).
  - The fleet is composed of G sensor generations. Generation g can only
    reliably detect/register near-miss events whose severity exceeds
    u0 + delta_g (older/lower-resolution sensor suites have a higher
    effective detection floor delta_g > 0).
  - By the GPD threshold-stability property, conditional on exceeding
    u0 + delta_g, the excess over that higher threshold is itself GPD
    with shape xi (unchanged) and scale sigma + xi*delta_g.

We compare:
  (a) NAIVE: pool all detected exceedances (referenced back to u0) across
      generations and fit a single GPD via MLE, ignoring which generation
      produced each observation.
  (b) CORRECTED: fit a single shared (sigma, xi) jointly across generations,
      using each generation's known delta_g in the threshold-stability
      relation (a generation-aware / stratified MLE).
"""

import numpy as np
from scipy import stats
from scipy.optimize import minimize

rng = np.random.default_rng(2026)

# ---- Ground truth ----
TRUE_XI = 0.15
TRUE_SIGMA = 1.0
U0 = 0.0

# ---- Fleet composition: (generation label -> (detection floor delta_g, fleet share)) ----
GENERATIONS = {
    "gen_newest": {"delta": 0.0, "share": 0.50},
    "gen_mid":    {"delta": 0.3, "share": 0.30},
    "gen_oldest": {"delta": 0.8, "share": 0.20},
}

N_EXCEEDANCES = 3000   # total near-miss events over u0 across the fleet, per replication
N_REPS = 500

def sample_one_fleet(n_total, rng):
    """Simulate one replication of pooled near-miss exceedances-over-u0."""
    labels = list(GENERATIONS.keys())
    shares = np.array([GENERATIONS[g]["share"] for g in labels])
    counts = rng.multinomial(n_total, shares)

    obs_values = []
    obs_gen = []
    for g, n_g in zip(labels, counts):
        delta_g = GENERATIONS[g]["delta"]
        local_scale = TRUE_SIGMA + TRUE_XI * delta_g  # threshold-stability relation
        local_excess = stats.genpareto.rvs(c=TRUE_XI, scale=local_scale, size=n_g, random_state=rng)
        observed_excess_over_u0 = delta_g + local_excess
        obs_values.append(observed_excess_over_u0)
        obs_gen.extend([g] * n_g)
    return np.concatenate(obs_values), np.array(obs_gen)


def naive_fit(values):
    """Pool everything, fit a single GPD via MLE, ignoring generation."""
    c_hat, loc_hat, scale_hat = stats.genpareto.fit(values, floc=0)
    return c_hat, scale_hat


def corrected_negloglik(params, values, gens):
    sigma, xi = params
    if sigma <= 1e-6:
        return 1e10
    nll = 0.0
    for g in GENERATIONS:
        delta_g = GENERATIONS[g]["delta"]
        mask = gens == g
        if not np.any(mask):
            continue
        local_excess = values[mask] - delta_g
        local_scale = sigma + xi * delta_g
        if local_scale <= 1e-6:
            return 1e10
        logpdf = stats.genpareto.logpdf(local_excess, c=xi, scale=local_scale)
        if not np.all(np.isfinite(logpdf)):
            return 1e10
        nll -= np.sum(logpdf)
    return nll


def corrected_fit(values, gens):
    x0 = np.array([1.0, 0.1])
    res = minimize(corrected_negloglik, x0, args=(values, gens), method="Nelder-Mead",
                    options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 2000})
    sigma_hat, xi_hat = res.x
    return xi_hat, sigma_hat


def return_level_prob(xi, sigma, high_level):
    """P(exceedance > high_level | exceeded u0), under fitted GPD(sigma, xi)."""
    return 1.0 - stats.genpareto.cdf(high_level, c=xi, scale=sigma)


if __name__ == "__main__":
    naive_xi, naive_sigma = [], []
    corr_xi, corr_sigma = [], []

    HIGH_LEVEL = 5.0  # a severe near-miss level, several sigma into the tail
    true_tail_prob = return_level_prob(TRUE_XI, TRUE_SIGMA, HIGH_LEVEL)
    naive_tail_prob, corr_tail_prob = [], []

    for r in range(N_REPS):
        values, gens = sample_one_fleet(N_EXCEEDANCES, rng)

        xi_n, sigma_n = naive_fit(values)
        naive_xi.append(xi_n)
        naive_sigma.append(sigma_n)
        naive_tail_prob.append(return_level_prob(xi_n, sigma_n, HIGH_LEVEL))

        xi_c, sigma_c = corrected_fit(values, gens)
        corr_xi.append(xi_c)
        corr_sigma.append(sigma_c)
        corr_tail_prob.append(return_level_prob(xi_c, sigma_c, HIGH_LEVEL))

    naive_xi = np.array(naive_xi); naive_sigma = np.array(naive_sigma)
    corr_xi = np.array(corr_xi); corr_sigma = np.array(corr_sigma)
    naive_tail_prob = np.array(naive_tail_prob); corr_tail_prob = np.array(corr_tail_prob)

    def summarize(name, arr, truth):
        bias = np.mean(arr) - truth
        rmse = np.sqrt(np.mean((arr - truth) ** 2))
        return f"{name:28s} mean={np.mean(arr):.4f}  bias={bias:+.4f}  rmse={rmse:.4f}"

    print(f"True xi = {TRUE_XI}, True sigma = {TRUE_SIGMA}")
    print(f"True P(excess > {HIGH_LEVEL}) = {true_tail_prob:.6f}  (1-in-{1/true_tail_prob:,.0f} exceedance events)")
    print()
    print("--- Shape parameter xi (tail heaviness) ---")
    print(summarize("naive pooled", naive_xi, TRUE_XI))
    print(summarize("generation-aware corrected", corr_xi, TRUE_XI))
    print()
    print("--- Scale parameter sigma ---")
    print(summarize("naive pooled", naive_sigma, TRUE_SIGMA))
    print(summarize("generation-aware corrected", corr_sigma, TRUE_SIGMA))
    print()
    print(f"--- Implied tail probability P(excess > {HIGH_LEVEL}) ---")
    print(summarize("naive pooled", naive_tail_prob, true_tail_prob))
    print(summarize("generation-aware corrected", corr_tail_prob, true_tail_prob))
    print()
    ratio_naive = np.mean(naive_tail_prob) / true_tail_prob
    ratio_corr = np.mean(corr_tail_prob) / true_tail_prob
    print(f"Naive method's tail-prob estimate is on average {ratio_naive:.2f}x the true value")
    print(f"Corrected method's tail-prob estimate is on average {ratio_corr:.2f}x the true value")

    # Save results for LaTeX table
    with open("sim_results.txt", "w") as f:
        f.write(f"TRUE_XI={TRUE_XI}\nTRUE_SIGMA={TRUE_SIGMA}\nHIGH_LEVEL={HIGH_LEVEL}\n")
        f.write(f"true_tail_prob={true_tail_prob}\n")
        f.write(f"naive_xi_mean={np.mean(naive_xi)}\nnaive_xi_bias={np.mean(naive_xi)-TRUE_XI}\nnaive_xi_rmse={np.sqrt(np.mean((naive_xi-TRUE_XI)**2))}\n")
        f.write(f"corr_xi_mean={np.mean(corr_xi)}\ncorr_xi_bias={np.mean(corr_xi)-TRUE_XI}\ncorr_xi_rmse={np.sqrt(np.mean((corr_xi-TRUE_XI)**2))}\n")
        f.write(f"naive_sigma_mean={np.mean(naive_sigma)}\nnaive_sigma_bias={np.mean(naive_sigma)-TRUE_SIGMA}\nnaive_sigma_rmse={np.sqrt(np.mean((naive_sigma-TRUE_SIGMA)**2))}\n")
        f.write(f"corr_sigma_mean={np.mean(corr_sigma)}\ncorr_sigma_bias={np.mean(corr_sigma)-TRUE_SIGMA}\ncorr_sigma_rmse={np.sqrt(np.mean((corr_sigma-TRUE_SIGMA)**2))}\n")
        f.write(f"naive_tailprob_mean={np.mean(naive_tail_prob)}\ncorr_tailprob_mean={np.mean(corr_tail_prob)}\n")
        f.write(f"naive_tailprob_ratio={ratio_naive}\ncorr_tailprob_ratio={ratio_corr}\n")
