"""Standardized reproduction runner for WWW 2023:
Li, Fu & He (2023), 'Everything Evolves in Personalized PageRank' (EvePPR).

Benchmarks Exact Power Iteration, EvePPR (exact incremental OSP + one-hot tracking),
and EvePPR-APP (OSP + Gauss-Southwell residual push) on:
  1. Bundled sx-mathoverflow temporal graph (24,818 nodes, 5 evolution snapshots)
     under both one-hot personalization shifts (upstream main.py) and dense
     degree-based personalization shifts (h_array_*.npy).
  2. Controlled synthetic evolving graph (1,000 nodes, 10 time steps) measuring
     accuracy-speedup trade-off and stationary equation residual.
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
import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code"))
import utils  # noqa: E402


def ppr_residual(P: sp.spmatrix, v: np.ndarray, h: np.ndarray, alpha: float) -> float:
    """L1 residual of the Personalized PageRank fixed-point equation v = alpha P v + (1-alpha) h."""
    return float(np.abs(v - (alpha * (P @ v) + (1.0 - alpha) * h)).sum())


def gauss_southwell_quiet(
    v: np.ndarray, P: sp.spmatrix, h: np.ndarray, alpha: float, epsilon: float, max_steps: int = 20000
) -> tuple[np.ndarray, int]:
    """Quiet, sparse-column-indexed version of upstream utils.gauss_southwell (identical math)."""
    P_csc = P.tocsc()
    x = v.copy()
    r = (1.0 - alpha) * h - (x - alpha * (P_csc @ x))
    steps = 0
    while steps < max_steps:
        idx = int(np.argmax(np.abs(r)))
        val = float(r[idx])
        if abs(val) <= epsilon:
            break
        x[idx] += val
        r[idx] = 0.0
        col_start, col_end = P_csc.indptr[idx], P_csc.indptr[idx + 1]
        r[P_csc.indices[col_start:col_end]] += alpha * val * P_csc.data[col_start:col_end]
        steps += 1
    return x, steps


def run_benchmark(alpha: float = 0.85, eps_osp: float = 1e-4, eps_gs: float = 1e-4, pi_iters: int = 50) -> dict:
    os.chdir(HERE / "code")
    results_dir = HERE / "results"
    results_dir.mkdir(exist_ok=True)

    P_list = [sp.load_npz("saved_data/P_matrix_start.npz").tocsr()]
    h_dense_list = [np.load("saved_data/h_array_start.npy")]
    for t in range(1, 6):
        P_list.append(sp.load_npz(f"saved_data/P_matrix_{t}.npz").tocsr())
        h_dense_list.append(np.load(f"saved_data/h_array_{t}.npy"))

    N = P_list[0].shape[0]
    rows = []

    # ------------------------------------------------------------------
    # Scenario 1A: Upstream main.py setting (one-hot personalization shift)
    # ------------------------------------------------------------------
    h_prev = np.zeros(N, dtype=np.float64)
    h_prev[0] = 1.0
    v_exact_prev = utils.calc_ppr_by_power_iteration(P_list[0], alpha, h_prev, pi_iters)
    v_app_prev = v_exact_prev.copy()
    v_eve_prev = v_exact_prev.copy()

    # Precompute one-hot basis only for active query indices 0..5 (exact equivalent of main.py)
    q_cache = {}
    M_cache = {}
    for idx in range(6):
        e_i = np.zeros(N, dtype=np.float64)
        e_i[idx] = 1.0
        q_cache[idx] = utils.calc_ppr_by_power_iteration(P_list[0], alpha, e_i, pi_iters)
        M_cache[idx] = P_list[0]

    for t in range(1, 6):
        P_prev, P_cur = P_list[t - 1], P_list[t]
        h_cur = np.zeros(N, dtype=np.float64)
        h_cur[t] = 1.0

        # Exact Power Iteration
        t0 = time.perf_counter()
        v_ex = utils.calc_ppr_by_power_iteration(P_cur, alpha, h_cur, pi_iters)
        t_ex = (time.perf_counter() - t0) * 1000.0

        # EvePPR-APP (OSP + Gauss-Southwell)
        t0 = time.perf_counter()
        v_mid_app = utils.osp(v_app_prev, P_prev, P_cur, alpha, eps_osp, 0)
        v_app, gs_steps = gauss_southwell_quiet(v_mid_app, P_cur, h_cur, alpha, eps_gs)
        t_app = (time.perf_counter() - t0) * 1000.0

        # EvePPR (Exact incremental OSP + one-hot tracking)
        t0 = time.perf_counter()
        v_mid = utils.osp(v_eve_prev, P_prev, P_cur, alpha, eps_osp, 0)
        delta_h = h_cur - h_prev
        nz_idx = np.nonzero(delta_h)[0]
        for idx in nz_idx:
            q_new = utils.osp(q_cache[int(idx)], M_cache[int(idx)], P_cur, alpha, eps_osp, 0)
            q_cache[int(idx)] = q_new
            M_cache[int(idx)] = P_cur
            v_mid = v_mid + delta_h[idx] * q_new
        v_eve = v_mid
        t_eve = (time.perf_counter() - t0) * 1000.0

        nnz_delta = int((P_cur - P_prev).nnz)
        for mname, vec, t_ms in [
            ("PowerIteration", v_ex, t_ex),
            ("EvePPR", v_eve, t_eve),
            ("EvePPR-APP", v_app, t_app),
        ]:
            rows.append({
                "scenario": "mathoverflow_onehot",
                "step": t,
                "nodes": N,
                "nnz_P": int(P_cur.nnz),
                "nnz_delta_P": nnz_delta,
                "method": mname,
                "l1_error": float(np.abs(vec - v_ex).sum()),
                "l2_error": float(np.linalg.norm(vec - v_ex)),
                "ppr_residual": ppr_residual(P_cur, vec, h_cur, alpha),
                "time_ms": t_ms,
                "speedup_vs_pi": t_ex / max(t_ms, 1e-9),
            })

        v_app_prev = v_app
        v_eve_prev = v_eve
        h_prev = h_cur

    # ------------------------------------------------------------------
    # Scenario 1B: Dense degree-weighted h_t + evolving P_t (saved h_array_*.npy)
    # ------------------------------------------------------------------
    v_dense_prev = utils.calc_ppr_by_power_iteration(P_list[0], alpha, h_dense_list[0], pi_iters)
    v_osp_prev = v_dense_prev.copy()
    v_app_d_prev = v_dense_prev.copy()

    for t in range(1, 6):
        P_prev, P_cur = P_list[t - 1], P_list[t]
        h_cur = h_dense_list[t]

        t0 = time.perf_counter()
        v_ex = utils.calc_ppr_by_power_iteration(P_cur, alpha, h_cur, pi_iters)
        t_ex = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        v_osp = utils.osp(v_osp_prev, P_prev, P_cur, alpha, eps_osp, 0)
        t_osp = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        v_mid = utils.osp(v_app_d_prev, P_prev, P_cur, alpha, eps_osp, 0)
        v_app_d, _ = gauss_southwell_quiet(v_mid, P_cur, h_cur, alpha, eps_gs)
        t_app_d = (time.perf_counter() - t0) * 1000.0

        nnz_delta = int((P_cur - P_prev).nnz)
        for mname, vec, t_ms in [
            ("PowerIteration", v_ex, t_ex),
            ("OSP-only", v_osp, t_osp),
            ("EvePPR-APP", v_app_d, t_app_d),
        ]:
            rows.append({
                "scenario": "mathoverflow_dense_h",
                "step": t,
                "nodes": N,
                "nnz_P": int(P_cur.nnz),
                "nnz_delta_P": nnz_delta,
                "method": mname,
                "l1_error": float(np.abs(vec - v_ex).sum()),
                "l2_error": float(np.linalg.norm(vec - v_ex)),
                "ppr_residual": ppr_residual(P_cur, vec, h_cur, alpha),
                "time_ms": t_ms,
                "speedup_vs_pi": t_ex / max(t_ms, 1e-9),
            })

        v_osp_prev = v_osp
        v_app_d_prev = v_app_d

    # ------------------------------------------------------------------
    # Scenario 2: Controlled synthetic evolving graph (1,000 nodes, 10 steps)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(42)
    n_syn = 1000
    G = nx.barabasi_albert_graph(n_syn, 4, seed=42).to_directed()

    def graph_to_col_stoch(graph: nx.DiGraph) -> sp.csr_matrix:
        A = nx.to_scipy_sparse_array(graph, dtype=np.float64).tocsc()
        col_sums = np.asarray(A.sum(axis=0)).ravel()
        inv = np.where(col_sums > 0, 1.0 / col_sums, 0.0)
        return (A @ sp.diags(inv)).tocsr()

    P_prev = graph_to_col_stoch(G)
    h_syn = np.full(n_syn, 1.0 / n_syn, dtype=np.float64)
    v_prev_osp = utils.calc_ppr_by_power_iteration(P_prev, alpha, h_syn, 60)
    v_prev_app = v_prev_osp.copy()

    for t in range(1, 11):
        # Add 25 random directed edges and drop 10 edges per time step
        for _ in range(25):
            u, v = int(rng.integers(0, n_syn)), int(rng.integers(0, n_syn))
            if u != v:
                G.add_edge(u, v)
        edges_list = list(G.edges())
        for idx_e in rng.choice(len(edges_list), size=min(10, len(edges_list)), replace=False):
            G.remove_edge(*edges_list[int(idx_e)])
        P_cur = graph_to_col_stoch(G)

        # Slightly perturb personalization vector h_t
        h_syn_new = h_syn.copy()
        boost = rng.choice(n_syn, size=5, replace=False)
        h_syn_new[boost] += 0.01
        h_syn_new /= h_syn_new.sum()

        t0 = time.perf_counter()
        v_ex = utils.calc_ppr_by_power_iteration(P_cur, alpha, h_syn_new, 60)
        t_ex = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        v_mid = utils.osp(v_prev_app, P_prev, P_cur, alpha, 1e-6, 0)
        v_app_s, _ = gauss_southwell_quiet(v_mid, P_cur, h_syn_new, alpha, 1e-6)
        t_app_s = (time.perf_counter() - t0) * 1000.0

        nnz_delta = int((P_cur - P_prev).nnz)
        for mname, vec, t_ms in [
            ("PowerIteration", v_ex, t_ex),
            ("EvePPR-APP", v_app_s, t_app_s),
        ]:
            rows.append({
                "scenario": "synthetic_ba1000",
                "step": t,
                "nodes": n_syn,
                "nnz_P": int(P_cur.nnz),
                "nnz_delta_P": nnz_delta,
                "method": mname,
                "l1_error": float(np.abs(vec - v_ex).sum()),
                "l2_error": float(np.linalg.norm(vec - v_ex)),
                "ppr_residual": ppr_residual(P_cur, vec, h_syn_new, alpha),
                "time_ms": t_ms,
                "speedup_vs_pi": t_ex / max(t_ms, 1e-9),
            })

        P_prev = P_cur
        v_prev_app = v_app_s
        h_syn = h_syn_new

    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "benchmark.csv", index=False)

    agg = (
        df.groupby(["scenario", "method"], sort=False)
        .agg(
            mean_l1_error=("l1_error", "mean"),
            mean_l2_error=("l2_error", "mean"),
            mean_residual=("ppr_residual", "mean"),
            mean_time_ms=("time_ms", "mean"),
            mean_speedup=("speedup_vs_pi", "mean"),
        )
        .reset_index()
    )
    agg.to_csv(results_dir / "summary_table.csv", index=False)

    # Diagnostic plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sub1 = df[df["scenario"] == "mathoverflow_onehot"]
    for m, col in [("PowerIteration", "#64748b"), ("EvePPR", "#0f766e"), ("EvePPR-APP", "#d97706")]:
        sm = sub1[sub1["method"] == m]
        axes[0].plot(sm["step"], sm["time_ms"], marker="o", label=m, color=col, linewidth=2)
    axes[0].set_title("sx-mathoverflow (24,818 nodes): Runtime per Update")
    axes[0].set_xlabel("Evolution snapshot t")
    axes[0].set_ylabel("Runtime (ms)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    for m, col in [("EvePPR", "#0f766e"), ("EvePPR-APP", "#d97706")]:
        sm = sub1[sub1["method"] == m]
        axes[1].plot(sm["step"], sm["l2_error"], marker="s", label=f"{m} (one-hot)", color=col, linewidth=2)
    sub2 = df[(df["scenario"] == "mathoverflow_dense_h") & (df["method"] == "EvePPR-APP")]
    axes[1].plot(sub2["step"], sub2["l2_error"], marker="^", linestyle="--", label="EvePPR-APP (dense h)", color="#1d4ed8", linewidth=2)
    axes[1].set_title("sx-mathoverflow: L2 Error vs Exact Power Iteration")
    axes[1].set_xlabel("Evolution snapshot t")
    axes[1].set_ylabel("L2 Error")
    axes[1].set_yscale("log")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(results_dir / "eveppr_comparison.png", dpi=150)
    plt.close(fig)

    summary = {
        "paper": "Li, Fu & He (2023) - WWW 2023 (EvePPR)",
        "config": {"alpha": alpha, "eps_osp": eps_osp, "eps_gs": eps_gs, "pi_iters": pi_iters},
        "aggregated": agg.to_dict(orient="records"),
    }
    with open(results_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(agg.to_string(index=False))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reproduce WWW 2023 EvePPR benchmarks.")
    parser.add_argument("--alpha", type=float, default=0.85)
    parser.add_argument("--eps-osp", type=float, default=1e-4)
    parser.add_argument("--eps-gs", type=float, default=1e-4)
    parser.add_argument("--pi-iters", type=int, default=50)
    args = parser.parse_args()
    run_benchmark(alpha=args.alpha, eps_osp=args.eps_osp, eps_gs=args.eps_gs, pi_iters=args.pi_iters)
