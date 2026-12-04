"""Standardized reproduction runner for ICML 2023 (Short Oral):
Kausik, Tan & Tewari (2023), 'Learning Mixtures of Markov Chains and MDPs'.

Reproduces the pure Markov-chain mixture learning pipeline (nActions = 1) using
the upstream mcmix modules (subspace.getEig, clustering.computeStat/getClusters,
emalg.getModelEstim/classify/em) across:
  1. Synthetic K=3 Markov-chain mixtures on S=12 states across horizons
     H in {20, 40, 60, 80, 120, 160}, explicitly computing each component's
     stationary distribution pi^(k), |lambda_2|, and exact total-variation mixing time t_mix.
  2. Multi-regime harder K=4 mixture on S=15 states with smaller spectral gap
     (slower mixing), demonstrating the ICML 2023 guarantee that required trajectory
     length scales directly with mixing time t_mix.

Compares:
  - Spectral clustering WITH subspace projection (ICML 2023 algorithm)
  - Spectral clustering WITHOUT subspace projection
  - Subspace-initialized Hard-EM & Soft-EM
  - Random-initialized Hard-EM baseline
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "mcmix"))
import clustering  # noqa: E402
import emalg  # noqa: E402
import subspace  # noqa: E402


def stationary_distribution(P: np.ndarray) -> np.ndarray:
    """Compute exact stationary distribution pi P = pi (Week 6)."""
    vals, vecs = np.linalg.eig(P.T)
    idx = int(np.argmin(np.abs(vals - 1.0)))
    pi = np.real(vecs[:, idx])
    if pi.sum() < 0:
        pi = -pi
    pi = np.maximum(pi, 0.0)
    return pi / pi.sum()


def second_eigenvalue_abs(P: np.ndarray) -> float:
    """Compute |lambda_2| of transition matrix P (Week 6)."""
    vals = np.sort(np.abs(np.linalg.eigvals(P)))[::-1]
    return float(vals[1]) if len(vals) > 1 else 0.0


def tv_mixing_time(P: np.ndarray, eps: float = 0.25, max_t: int = 500) -> int:
    """Exact total-variation mixing time t_mix(eps) = min{t: max_i 0.5 ||P^t(i,.) - pi||_1 <= eps}."""
    pi = stationary_distribution(P)
    Pt = np.eye(P.shape[0])
    for t in range(1, max_t + 1):
        Pt = Pt @ P
        tv = 0.5 * np.max(np.abs(Pt - pi[None, :]).sum(axis=1))
        if tv <= eps:
            return t
    return max_t


def build_mixture_chains(K: int, n_states: int, persistence: float, seed: int) -> np.ndarray:
    """Construct K well-separated, irreducible, aperiodic Markov chains with controllable mixing."""
    rng = np.random.default_rng(seed)
    Ps = np.zeros((K, n_states, n_states), dtype=np.float64)
    for k in range(K):
        # Structured drift/community transition pattern distinct per component k
        base = np.zeros((n_states, n_states), dtype=np.float64)
        shift = (k + 1) % n_states
        for s in range(n_states):
            base[s, s] += persistence
            base[s, (s + shift) % n_states] += (1.0 - persistence) * 0.65
            base[s, (s + 2 * shift + 1) % n_states] += (1.0 - persistence) * 0.25
        # Small Dirichlet noise for realistic heterogeneity while staying strictly positive
        noise = rng.dirichlet(np.ones(n_states) * 0.6, size=n_states)
        P = 0.85 * base + 0.15 * noise
        P /= P.sum(axis=1, keepdims=True)
        Ps[k] = P
    return Ps


def sample_mixture_trajectories(
    Ps: np.ndarray, n_traj_per_k: int, horizon: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate (states, nextstates, labels) from K Markov chains starting from stationary dists."""
    rng = np.random.default_rng(seed)
    K, S, _ = Ps.shape
    pis = [stationary_distribution(Ps[k]) for k in range(K)]

    total = K * n_traj_per_k
    states = np.zeros((total, horizon), dtype=np.int64)
    nextstates = np.zeros((total, horizon), dtype=np.int64)
    labels = np.zeros(total, dtype=np.int64)

    row = 0
    for k in range(K):
        P = Ps[k]
        cdf = np.cumsum(P, axis=1)
        cdf[:, -1] = 1.0
        for _ in range(n_traj_per_k):
            cur = int(rng.choice(S, p=pis[k]))
            for t in range(horizon):
                states[row, t] = cur
                u = rng.random()
                nxt = int(np.searchsorted(cdf[cur], u))
                nextstates[row, t] = nxt
                cur = nxt
            labels[row] = k
            row += 1

    perm = rng.permutation(total)
    return states[perm], nextstates[perm], labels[perm]


def matched_frob_error(P_hat: np.ndarray, P_true: np.ndarray) -> float:
    """Best-permutation mean Frobenius error ||P_hat_perm(k) - P_true_k||_F."""
    K = P_true.shape[0]
    cost = np.zeros((K, K), dtype=np.float64)
    for i in range(K):
        for j in range(K):
            cost[i, j] = np.linalg.norm(P_hat[i] - P_true[j], ord="fro")
    r_ind, c_ind = linear_sum_assignment(cost)
    return float(np.mean([cost[r, c] for r, c in zip(r_ind, c_ind)]))


def pick_threshold_by_quantile(stat: np.ndarray, K: int) -> float:
    """Data-driven threshold selection (no label leakage): use the (1/K)-quantile of off-diagonal stats."""
    n = stat.shape[0]
    off = stat[~np.eye(n, dtype=bool)]
    return float(np.quantile(off, 1.0 / K))


def run_single_experiment(
    Ps: np.ndarray, horizon: int, n_traj_per_k: int, trial_seed: int
) -> dict:
    K, S, _ = Ps.shape
    A = 1
    states, nextstates, labels = sample_mixture_trajectories(Ps, n_traj_per_k, horizon, trial_seed)
    actions = np.zeros_like(states)
    n_traj = len(labels)

    onehotsa = np.eye(S, dtype=np.float64)[states][:, :, :, None]  # (N, H, S, 1)
    onehotsp = np.eye(S, dtype=np.float64)[nextstates]             # (N, H, S)

    q = max(2, horizon // 4)
    omega1 = np.arange(0, 2 * q)
    omega2 = np.arange(2 * q, horizon)
    if len(omega2) < 2:
        omega1 = np.arange(0, horizon // 2)
        omega2 = np.arange(horizon // 2, horizon)

    sz = n_traj // 3
    t0 = time.perf_counter()

    # 1) Subspace estimation (upstream subspace.getEig)
    _, eigvecsa = subspace.getEig(
        onehotsa[:sz], onehotsp[:sz], omega1, omega2, K, wt=True, smalldata=True
    )

    # 2) Empirical next-state probabilities on clustering split (upstream subspace.geth)
    hs = np.array([
        subspace.geth(onehotsa[sz:, omega1, :, :], onehotsp[sz:, omega1, :]),
        subspace.geth(onehotsa[sz:, omega2, :, :], onehotsp[sz:, omega2, :]),
    ])

    # 3) Dissimilarity statistic WITH and WITHOUT subspace projection (upstream clustering.computeStat)
    stat_proj = clustering.computeStat(hs, eigvecsa, numpy=True, smalldata=True, proj=True)
    stat_noproj = clustering.computeStat(hs, eigvecsa, numpy=True, smalldata=True, proj=False)

    # Symmetrize & cluster with data-driven threshold (1/K quantile)
    stat_proj = 0.5 * (stat_proj + stat_proj.T)
    stat_noproj = 0.5 * (stat_noproj + stat_noproj.T)
    tau_proj = pick_threshold_by_quantile(stat_proj, K)
    tau_noproj = pick_threshold_by_quantile(stat_noproj, K)

    np.random.seed(trial_seed)
    clust_proj = clustering.getClusters(stat_proj, thresh=tau_proj, K=K)
    clust_noproj = clustering.getClusters(stat_noproj, thresh=tau_noproj, K=K)

    acc_proj = float(clustering.getAcc(clust_proj, labels[sz:], K))
    acc_noproj = float(clustering.getAcc(clust_noproj, labels[sz:], K))

    # 4) Estimate K transition matrices from spectral clusters & classify all trajectories
    Phat_init = emalg.getModelEstim(clust_proj, states[sz:], actions[sz:], nextstates[sz:], K, S, A, hard=True)
    # Smooth zero entries slightly to prevent log(0) in EM classification
    Phat_init = (Phat_init + 1e-4)
    Phat_init /= Phat_init.sum(axis=-1, keepdims=True)
    frob_proj = matched_frob_error(Phat_init[:, :, 0, :], Ps)

    prior_init = np.bincount(clust_proj, minlength=K).astype(np.float64) + 1.0
    prior_init /= prior_init.sum()
    sw_init = emalg.getStartWeights(states[sz:], clust_proj, K, S, hard=True)
    sw_init = (sw_init + 1e-4)
    sw_init /= sw_init.sum(axis=-1, keepdims=True)

    map_labs = emalg.classify(
        Phat_init, states, actions, nextstates, policy=None, reg=1, prior=prior_init, startweights=sw_init, labs=True
    )

    # 5) Subspace-initialized Hard-EM (upstream emalg.em)
    np.random.seed(trial_seed + 1)
    em_labs, em_model, _ = emalg.em(
        map_labs, Phat_init.copy(), states, actions, nextstates, labels,
        K=K, nStates=S, nActions=A, prior=prior_init.copy(),
        max_iter=40, min_iter=5, reg=1, permute=True, verbose=False, hard=True
    )
    acc_subspace_em = float(clustering.getAcc(em_labs, labels, K))
    frob_subspace_em = matched_frob_error(em_model[:, :, 0, :], Ps)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # 6) Random-initialized Hard-EM baseline (average of 5 restarts)
    rand_accs, rand_frobs = [], []
    for r in range(5):
        np.random.seed(trial_seed * 100 + r)
        rlabs = np.random.choice(K, size=n_traj)
        rmodel = emalg.getModelEstim(rlabs, states, actions, nextstates, K, S, A, hard=True)
        rmodel = (rmodel + 1e-4)
        rmodel /= rmodel.sum(axis=-1, keepdims=True)
        rlabs_out, rmodel_out, _ = emalg.em(
            rlabs, rmodel, states, actions, nextstates, labels,
            K=K, nStates=S, nActions=A, prior=np.full(K, 1.0 / K),
            max_iter=40, min_iter=5, reg=0, permute=True, verbose=False, hard=True
        )
        rand_accs.append(float(clustering.getAcc(rlabs_out, labels, K)))
        rand_frobs.append(matched_frob_error(rmodel_out[:, :, 0, :], Ps))

    return {
        "acc_subspace_cluster": acc_proj,
        "acc_noproj_cluster": acc_noproj,
        "acc_subspace_em": acc_subspace_em,
        "acc_random_em": float(np.mean(rand_accs)),
        "frob_subspace_cluster": frob_proj,
        "frob_subspace_em": frob_subspace_em,
        "frob_random_em": float(np.mean(rand_frobs)),
        "time_ms": elapsed_ms,
    }


def run_benchmark(seed: int = 42, trials: int = 5, n_traj_per_k: int = 60) -> dict:
    os.chdir(HERE)
    results_dir = HERE / "results"
    results_dir.mkdir(exist_ok=True)

    regimes = [
        ("fast_mixing_K3_S12", 3, 12, 0.25, [20, 40, 60, 80, 120, 160]),
        ("slow_mixing_K4_S15", 4, 15, 0.65, [20, 40, 60, 80, 120, 160]),
    ]

    rows = []
    regime_meta = {}

    for rname, K, S, persistence, horizons in regimes:
        Ps = build_mixture_chains(K, S, persistence, seed=seed + K * 10)
        lam2s = [second_eigenvalue_abs(Ps[k]) for k in range(K)]
        tmixs = [tv_mixing_time(Ps[k], eps=0.25) for k in range(K)]
        regime_meta[rname] = {
            "K": K,
            "n_states": S,
            "persistence": persistence,
            "lambda2_per_component": [round(x, 4) for x in lam2s],
            "t_mix_eps025_per_component": tmixs,
            "max_t_mix": int(max(tmixs)),
        }

        for H in horizons:
            for tr in range(trials):
                res = run_single_experiment(Ps, horizon=H, n_traj_per_k=n_traj_per_k, trial_seed=seed * 100 + H + tr)
                res.update({
                    "regime": rname,
                    "K": K,
                    "n_states": S,
                    "horizon": H,
                    "max_t_mix": int(max(tmixs)),
                    "trial": tr,
                })
                rows.append(res)

    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "benchmark.csv", index=False)

    agg = (
        df.groupby(["regime", "horizon", "max_t_mix"], sort=False)
        .agg(
            acc_subspace=("acc_subspace_cluster", "mean"),
            acc_noproj=("acc_noproj_cluster", "mean"),
            acc_subspace_em=("acc_subspace_em", "mean"),
            acc_random_em=("acc_random_em", "mean"),
            frob_subspace_em=("frob_subspace_em", "mean"),
            frob_random_em=("frob_random_em", "mean"),
            time_ms=("time_ms", "mean"),
        )
        .reset_index()
    )
    agg.to_csv(results_dir / "summary_table.csv", index=False)

    # Diagnostic plot: clustering accuracy & transition matrix error vs trajectory length H
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for idx_r, (rname, _, _, _, _) in enumerate(regimes):
        sub = agg[agg["regime"] == rname]
        ax = axes[idx_r]
        ax.plot(sub["horizon"], sub["acc_subspace"] * 100, marker="o", label="Subspace Spectral Cluster", color="#0f766e", linewidth=2)
        ax.plot(sub["horizon"], sub["acc_noproj"] * 100, marker="x", linestyle="--", label="No-Subspace Cluster", color="#64748b", linewidth=1.8)
        ax.plot(sub["horizon"], sub["acc_subspace_em"] * 100, marker="s", label="Subspace + EM (ICML'23)", color="#1d4ed8", linewidth=2.2)
        ax.plot(sub["horizon"], sub["acc_random_em"] * 100, marker="^", linestyle=":", label="Random-Init EM", color="#d97706", linewidth=2)
        tm = int(sub["max_t_mix"].iloc[0])
        ax.set_title(f"{rname} (max t_mix = {tm})")
        ax.set_xlabel("Trajectory length H")
        ax.set_ylabel("Trajectory Clustering Accuracy (%)")
        ax.set_ylim(20, 105)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(results_dir / "mdpmix_comparison.png", dpi=150)
    plt.close(fig)

    summary = {
        "paper": "Kausik, Tan & Tewari (2023) - ICML 2023 Short Oral",
        "config": {"seed": seed, "trials": trials, "n_traj_per_k": n_traj_per_k},
        "regimes": regime_meta,
        "aggregated": agg.to_dict(orient="records"),
    }
    with open(results_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(agg.to_string(index=False))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reproduce ICML 2023 Markov-chain mixture learning benchmarks.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--n-traj-per-k", type=int, default=60)
    args = parser.parse_args()
    run_benchmark(seed=args.seed, trials=args.trials, n_traj_per_k=args.n_traj_per_k)
