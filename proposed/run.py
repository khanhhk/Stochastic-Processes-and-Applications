"""Benchmark runner for the proposed method: Online Fair-EvePPR.

Evaluates 5 methods across 10 evolution steps on 3 real group-labeled networks
(books, blogs, mind) under TWO dynamic regimes:
  - drift_3pct     : 3% edges added (homophily-biased) + 2% deleted per step
  - streaming_1pct : 1% edges added (homophily-biased) + 0.5% deleted per step

Methods compared:
  1. Dynamic-EvePPR          (WWW 2023 baseline: fast incremental PageRank, no fairness)
  2. Scratch-FairGD          (WSDM 2026 baseline: cold-start FairGD from P_raw at every t)
  3. WarmStart-FairGD        (Ablation: inherits P_hat_{t-1}, cold-start PI & adjoint)
  4. Online-Fair-EvePPR      (Proposed: inherits P_hat_{t-1} + primal & adjoint OSP, C(P))
  5. Online-Fair-EvePPR-Box  (Proposed with WSDM C'(P) box constraint delta=0.5, eps=0.1)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import spearmanr

from fair_eveppr import (
    cross_group_hitting_time,
    google_lambda2_abs,
    optimize_fair_pagerank,
    pagerank_osp,
    pagerank_power_iteration,
    project_simplex_1d,
    project_simplex_box_1d,
    row_normalize,
    stationary_residual,
    warm_start_transition,
)


def load_real_graph(dataset: str, data_root: Path) -> tuple[nx.DiGraph, np.ndarray]:
    """Load real group-labeled directed graph (books, blogs, or mind)."""
    if dataset == "mind":
        G = nx.read_gexf(data_root / "mind" / "mind.gexf")
        G = nx.convert_node_labels_to_integers(nx.DiGraph(G))
        nodes = list(G.nodes())
        raw_labels = np.array([G.nodes[n]["label"] for n in nodes])
    else:
        G = nx.DiGraph()
        links_path = data_root / dataset / f"{dataset}.links"
        attr_path = data_root / dataset / f"{dataset}.attr"
        with open(attr_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    G.add_node(int(parts[0]), label=int(parts[1]))
        with open(links_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    u, v = int(parts[0]), int(parts[1])
                    if u in G and v in G:
                        G.add_edge(u, v)
        if dataset == "books":
            G = nx.DiGraph(nx.Graph(G))
        nodes = sorted(G.nodes())
        G = nx.convert_node_labels_to_integers(G.subgraph(nodes).copy(), ordering="sorted")
        nodes = list(G.nodes())
        raw_labels = np.array([G.nodes[n]["label"] for n in nodes])

    uniq = np.unique(raw_labels)
    mapping = {lab: idx for idx, lab in enumerate(uniq)}
    labels = np.array([mapping[lab] for lab in raw_labels], dtype=np.int64)
    return G, labels


def evolve_graph_sequence(
    G0: nx.DiGraph,
    labels: np.ndarray,
    n_steps: int = 10,
    add_frac: float = 0.03,
    del_frac: float = 0.02,
    homophily_bias: float = 0.75,
    seed: int = 42,
) -> list[sp.csr_matrix]:
    """Generate a sequence of evolving transition matrices P_0, P_1, ..., P_T."""
    rng = np.random.default_rng(seed)
    G = G0.copy()
    N = G.number_of_nodes()
    nodelist = list(range(N))
    maj_group = int(np.argmax(np.bincount(labels)))
    maj_nodes = np.where(labels == maj_group)[0]
    all_nodes = np.arange(N)

    Ps = [row_normalize(nx.to_scipy_sparse_array(G, nodelist=nodelist, dtype=np.float64).tocsr())]
    for _ in range(n_steps):
        cur_edges = list(G.edges())
        n_del = max(1, int(len(cur_edges) * del_frac))
        n_add = max(1, int(len(cur_edges) * add_frac))

        del_idx = rng.choice(len(cur_edges), size=min(n_del, len(cur_edges)), replace=False)
        for idx in del_idx:
            u, v = cur_edges[int(idx)]
            if G.out_degree(u) > 1:
                G.remove_edge(u, v)

        added = 0
        attempts = 0
        while added < n_add and attempts < n_add * 10:
            attempts += 1
            u = int(rng.choice(all_nodes))
            if rng.random() < homophily_bias:
                v = int(rng.choice(maj_nodes))
            else:
                v = int(rng.choice(all_nodes))
            if u != v and not G.has_edge(u, v):
                G.add_edge(u, v)
                added += 1

        Ps.append(row_normalize(nx.to_scipy_sparse_array(G, nodelist=nodelist, dtype=np.float64).tocsr()))
    return Ps


def run_benchmark(n_steps: int = 10, gamma: float = 0.15, seed: int = 42) -> dict:
    here = Path(__file__).resolve().parent
    data_root = here.parent / "fair_pagerank" / "data"
    results_dir = here / "results"
    results_dir.mkdir(exist_ok=True)

    # Warm up Numba JIT projections once before timing
    project_simplex_1d(np.array([0.4, 0.6], dtype=np.float64))
    project_simplex_box_1d(
        np.array([0.4, 0.6], dtype=np.float64),
        np.array([0.1, 0.1], dtype=np.float64),
        np.array([0.9, 0.9], dtype=np.float64),
    )

    regimes = [
        ("drift_3pct", 0.03, 0.02),
        ("streaming_1pct", 0.01, 0.005),
    ]
    dataset_specs = [
        ("books", 10.0),
        ("blogs", 10.0),
        ("mind", 10.0),
    ]

    rows = []
    hitting_rows = []

    for rname, add_f, del_f in regimes:
        for ds, lr in dataset_specs:
            G0, labels = load_real_graph(ds, data_root)
            K = int(labels.max()) + 1
            target_phi = np.full(K, 1.0 / K, dtype=np.float64)
            Ps_raw = evolve_graph_sequence(
                G0, labels, n_steps=n_steps, add_frac=add_f, del_frac=del_f, seed=seed
            )

            P0 = Ps_raw[0]
            pi0_raw, _ = pagerank_power_iteration(P0, gamma=gamma, tol=1e-10)
            init_fair = optimize_fair_pagerank(P0, labels, target_phi, gamma=gamma, lr=lr, max_iter=80, tol=1e-6)
            init_box = optimize_fair_pagerank(
                P0, labels, target_phi, gamma=gamma, lr=lr, max_iter=80, tol=1e-6,
                box_delta=0.5, box_epsilon=0.1, P_raw_ref=P0,
            )

            state = {
                "Dynamic-EvePPR": {"P": P0, "pi": pi0_raw, "Y": None},
                "Scratch-FairGD": {"P": init_fair.P_hat, "pi": init_fair.pi, "Y": None},
                "WarmStart-FairGD": {"P": init_fair.P_hat, "pi": init_fair.pi, "Y": None},
                "Online-Fair-EvePPR": {"P": init_fair.P_hat, "pi": init_fair.pi, "Y": init_fair.Y_adj},
                "Online-Fair-EvePPR-Box": {"P": init_box.P_hat, "pi": init_box.pi, "Y": init_box.Y_adj},
            }

            counts = np.bincount(labels)
            min_g = int(np.argmin(counts))
            maj_g = int(np.argmax(counts))
            if rname == "drift_3pct":
                ht_t0_raw = cross_group_hitting_time(P0, labels, maj_g, min_g, gamma=gamma)
                ht_t0_fair = cross_group_hitting_time(init_fair.P_hat, labels, maj_g, min_g, gamma=gamma)
                lam2_t0_raw = google_lambda2_abs(P0, gamma=gamma)
                lam2_t0_fair = google_lambda2_abs(init_fair.P_hat, gamma=gamma)

            for t in range(1, n_steps + 1):
                P_raw_prev = Ps_raw[t - 1]
                P_raw_cur = Ps_raw[t]
                raw_norm = max(float(np.linalg.norm(P_raw_cur.data)), 1e-12)

                # 1) Dynamic-EvePPR
                t0 = time.perf_counter()
                pi_eve, mv_eve = pagerank_osp(state["Dynamic-EvePPR"]["pi"], P_raw_prev, P_raw_cur, gamma=gamma, eps=1e-8)
                ms_eve = (time.perf_counter() - t0) * 1000.0
                g_eve = np.array([float(pi_eve[labels == k].sum()) for k in range(K)])
                rows.append({
                    "regime": rname, "dataset": ds, "step": t, "method": "Dynamic-EvePPR",
                    "iters": 0, "primal_matvecs": mv_eve, "adjoint_matvecs": 0,
                    "total_matvecs": mv_eve,
                    "fairness_loss": float(np.mean((g_eve - target_phi) ** 2)),
                    "max_group_gap": float(np.max(np.abs(g_eve - target_phi))),
                    "weight_shift_vs_raw": 0.0,
                    "temporal_P_jitter": float(np.linalg.norm((P_raw_cur - state["Dynamic-EvePPR"]["P"]).data) / raw_norm),
                    "temporal_rank_spearman": float(spearmanr(state["Dynamic-EvePPR"]["pi"], pi_eve).statistic),
                    "stationary_residual": stationary_residual(P_raw_cur, pi_eve, gamma=gamma),
                    "time_ms": ms_eve,
                })
                state["Dynamic-EvePPR"] = {"P": P_raw_cur, "pi": pi_eve, "Y": None}

                # 2) Scratch-FairGD
                t0 = time.perf_counter()
                r_scr = optimize_fair_pagerank(P_raw_cur, labels, target_phi, gamma=gamma, lr=lr, max_iter=80, tol=1e-6)
                ms_scr = (time.perf_counter() - t0) * 1000.0
                rows.append({
                    "regime": rname, "dataset": ds, "step": t, "method": "Scratch-FairGD",
                    "iters": r_scr.iters, "primal_matvecs": r_scr.primal_matvecs,
                    "adjoint_matvecs": r_scr.adjoint_matvecs,
                    "total_matvecs": r_scr.primal_matvecs + r_scr.adjoint_matvecs,
                    "fairness_loss": r_scr.fairness_loss, "max_group_gap": r_scr.max_group_gap,
                    "weight_shift_vs_raw": float(np.linalg.norm((r_scr.P_hat - P_raw_cur).data) / raw_norm),
                    "temporal_P_jitter": float(np.linalg.norm((r_scr.P_hat - state["Scratch-FairGD"]["P"]).data) / raw_norm),
                    "temporal_rank_spearman": float(spearmanr(state["Scratch-FairGD"]["pi"], r_scr.pi).statistic),
                    "stationary_residual": stationary_residual(r_scr.P_hat, r_scr.pi, gamma=gamma),
                    "time_ms": ms_scr,
                })
                state["Scratch-FairGD"] = {"P": r_scr.P_hat, "pi": r_scr.pi, "Y": None}

                # 3) WarmStart-FairGD (ablation)
                t0 = time.perf_counter()
                P_warm_a = warm_start_transition(state["WarmStart-FairGD"]["P"], P_raw_cur)
                r_ws = optimize_fair_pagerank(P_warm_a, labels, target_phi, gamma=gamma, lr=lr, max_iter=80, tol=1e-6)
                ms_ws = (time.perf_counter() - t0) * 1000.0
                rows.append({
                    "regime": rname, "dataset": ds, "step": t, "method": "WarmStart-FairGD",
                    "iters": r_ws.iters, "primal_matvecs": r_ws.primal_matvecs,
                    "adjoint_matvecs": r_ws.adjoint_matvecs,
                    "total_matvecs": r_ws.primal_matvecs + r_ws.adjoint_matvecs,
                    "fairness_loss": r_ws.fairness_loss, "max_group_gap": r_ws.max_group_gap,
                    "weight_shift_vs_raw": float(np.linalg.norm((r_ws.P_hat - P_raw_cur).data) / raw_norm),
                    "temporal_P_jitter": float(np.linalg.norm((r_ws.P_hat - state["WarmStart-FairGD"]["P"]).data) / raw_norm),
                    "temporal_rank_spearman": float(spearmanr(state["WarmStart-FairGD"]["pi"], r_ws.pi).statistic),
                    "stationary_residual": stationary_residual(r_ws.P_hat, r_ws.pi, gamma=gamma),
                    "time_ms": ms_ws,
                })
                state["WarmStart-FairGD"] = {"P": r_ws.P_hat, "pi": r_ws.pi, "Y": None}

                # 4) Online-Fair-EvePPR (C(P))
                t0 = time.perf_counter()
                P_warm_f = warm_start_transition(state["Online-Fair-EvePPR"]["P"], P_raw_cur)
                r_on = optimize_fair_pagerank(
                    P_warm_f, labels, target_phi, gamma=gamma, lr=lr, max_iter=80, tol=1e-6,
                    use_osp=True,
                    pi_warm=state["Online-Fair-EvePPR"]["pi"],
                    P_prev_for_osp=state["Online-Fair-EvePPR"]["P"],
                    Y_warm=state["Online-Fair-EvePPR"]["Y"],
                    eps_osp=1e-7, eps_adj=1e-6,
                )
                ms_on = (time.perf_counter() - t0) * 1000.0
                rows.append({
                    "regime": rname, "dataset": ds, "step": t, "method": "Online-Fair-EvePPR",
                    "iters": r_on.iters, "primal_matvecs": r_on.primal_matvecs,
                    "adjoint_matvecs": r_on.adjoint_matvecs,
                    "total_matvecs": r_on.primal_matvecs + r_on.adjoint_matvecs,
                    "fairness_loss": r_on.fairness_loss, "max_group_gap": r_on.max_group_gap,
                    "weight_shift_vs_raw": float(np.linalg.norm((r_on.P_hat - P_raw_cur).data) / raw_norm),
                    "temporal_P_jitter": float(np.linalg.norm((r_on.P_hat - state["Online-Fair-EvePPR"]["P"]).data) / raw_norm),
                    "temporal_rank_spearman": float(spearmanr(state["Online-Fair-EvePPR"]["pi"], r_on.pi).statistic),
                    "stationary_residual": stationary_residual(r_on.P_hat, r_on.pi, gamma=gamma),
                    "time_ms": ms_on,
                })
                state["Online-Fair-EvePPR"] = {"P": r_on.P_hat, "pi": r_on.pi, "Y": r_on.Y_adj}

                # 5) Online-Fair-EvePPR-Box (C'(P): delta=0.5, epsilon=0.1)
                t0 = time.perf_counter()
                P_warm_b = warm_start_transition(state["Online-Fair-EvePPR-Box"]["P"], P_raw_cur)
                r_bx = optimize_fair_pagerank(
                    P_warm_b, labels, target_phi, gamma=gamma, lr=lr, max_iter=80, tol=1e-6,
                    use_osp=True,
                    pi_warm=state["Online-Fair-EvePPR-Box"]["pi"],
                    P_prev_for_osp=state["Online-Fair-EvePPR-Box"]["P"],
                    Y_warm=state["Online-Fair-EvePPR-Box"]["Y"],
                    eps_osp=1e-7, eps_adj=1e-6,
                    box_delta=0.5, box_epsilon=0.1, P_raw_ref=P_raw_cur,
                )
                ms_bx = (time.perf_counter() - t0) * 1000.0
                rows.append({
                    "regime": rname, "dataset": ds, "step": t, "method": "Online-Fair-EvePPR-Box",
                    "iters": r_bx.iters, "primal_matvecs": r_bx.primal_matvecs,
                    "adjoint_matvecs": r_bx.adjoint_matvecs,
                    "total_matvecs": r_bx.primal_matvecs + r_bx.adjoint_matvecs,
                    "fairness_loss": r_bx.fairness_loss, "max_group_gap": r_bx.max_group_gap,
                    "weight_shift_vs_raw": float(np.linalg.norm((r_bx.P_hat - P_raw_cur).data) / raw_norm),
                    "temporal_P_jitter": float(np.linalg.norm((r_bx.P_hat - state["Online-Fair-EvePPR-Box"]["P"]).data) / raw_norm),
                    "temporal_rank_spearman": float(spearmanr(state["Online-Fair-EvePPR-Box"]["pi"], r_bx.pi).statistic),
                    "stationary_residual": stationary_residual(r_bx.P_hat, r_bx.pi, gamma=gamma),
                    "time_ms": ms_bx,
                })
                state["Online-Fair-EvePPR-Box"] = {"P": r_bx.P_hat, "pi": r_bx.pi, "Y": r_bx.Y_adj}

            if rname == "drift_3pct":
                ht_tT_raw = cross_group_hitting_time(Ps_raw[-1], labels, maj_g, min_g, gamma=gamma)
                ht_tT_on = cross_group_hitting_time(state["Online-Fair-EvePPR"]["P"], labels, maj_g, min_g, gamma=gamma)
                lam2_tT_raw = google_lambda2_abs(Ps_raw[-1], gamma=gamma)
                lam2_tT_on = google_lambda2_abs(state["Online-Fair-EvePPR"]["P"], gamma=gamma)
                hitting_rows.append({
                    "dataset": ds,
                    "minority_group": min_g,
                    "majority_group": maj_g,
                    "ht_maj_to_min_t0_raw": ht_t0_raw,
                    "ht_maj_to_min_t0_fair": ht_t0_fair,
                    "ht_maj_to_min_tT_raw": ht_tT_raw,
                    "ht_maj_to_min_tT_online_fair": ht_tT_on,
                    "ht_reduction_tT_pct": (1.0 - ht_tT_on / max(ht_tT_raw, 1e-12)) * 100.0,
                    "lambda2_t0_raw": lam2_t0_raw,
                    "lambda2_t0_fair": lam2_t0_fair,
                    "lambda2_tT_raw": lam2_tT_raw,
                    "lambda2_tT_online_fair": lam2_tT_on,
                })

    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "benchmark.csv", index=False)

    agg = (
        df.groupby(["regime", "dataset", "method"], sort=False)
        .agg(
            mean_iters=("iters", "mean"),
            mean_matvecs=("total_matvecs", "mean"),
            mean_gap=("max_group_gap", "mean"),
            mean_wshift=("weight_shift_vs_raw", "mean"),
            mean_jitter=("temporal_P_jitter", "mean"),
            mean_time_ms=("time_ms", "mean"),
            max_residual=("stationary_residual", "max"),
        )
        .reset_index()
    )
    scratch_map = agg[agg["method"] == "Scratch-FairGD"].set_index(["regime", "dataset"])
    agg["speedup_vs_scratch"] = agg.apply(
        lambda r: float(scratch_map.loc[(r["regime"], r["dataset"]), "mean_time_ms"]) / max(r["mean_time_ms"], 1e-9),
        axis=1,
    )
    agg["matvec_reduction_x"] = agg.apply(
        lambda r: float(scratch_map.loc[(r["regime"], r["dataset"]), "mean_matvecs"]) / max(r["mean_matvecs"], 1e-9),
        axis=1,
    )
    agg.to_csv(results_dir / "summary_table.csv", index=False)

    ht_df = pd.DataFrame(hitting_rows)
    ht_df.to_csv(results_dir / "hitting_and_spectral.csv", index=False)

    # Diagnostic 2x3 plot (Row 1: drift_3pct, Row 2: streaming_1pct) with clean top legend
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6))
    datasets = [d[0] for d in dataset_specs]
    x = np.arange(len(datasets))
    methods = [
        "Dynamic-EvePPR", "Scratch-FairGD", "WarmStart-FairGD",
        "Online-Fair-EvePPR", "Online-Fair-EvePPR-Box",
    ]
    colors = {
        "Dynamic-EvePPR": "#94a3b8",
        "Scratch-FairGD": "#dc2626",
        "WarmStart-FairGD": "#d97706",
        "Online-Fair-EvePPR": "#0f766e",
        "Online-Fair-EvePPR-Box": "#1d4ed8",
    }
    w = 0.16

    for r_idx, (rname, _, _) in enumerate(regimes):
        sub_r = agg[agg["regime"] == rname]
        for idx_m, m in enumerate(methods):
            sub = sub_r[sub_r["method"] == m].set_index("dataset").reindex(datasets)
            offs = (idx_m - 2.0) * w
            axes[r_idx, 0].bar(x + offs, sub["mean_gap"], w, label=m, color=colors[m])
            axes[r_idx, 1].bar(x + offs, sub["mean_matvecs"], w, label=m, color=colors[m])
            axes[r_idx, 2].bar(x + offs, sub["mean_time_ms"], w, label=m, color=colors[m])

        axes[r_idx, 0].set_ylabel(f"{rname}\nMax |PR_g - phi_g|")
        axes[r_idx, 0].set_yscale("log")
        axes[r_idx, 1].set_ylabel("Primal + Adjoint MatVecs")
        axes[r_idx, 1].set_yscale("log")
        axes[r_idx, 2].set_ylabel("Wall-clock time (ms)")
        for c_idx in range(3):
            axes[r_idx, c_idx].set_xticks(x)
            axes[r_idx, c_idx].set_xticklabels(datasets)
            axes[r_idx, c_idx].grid(axis="y", alpha=0.3)

    axes[0, 0].set_title("Group Fairness Gap (Lower = Fairer)")
    axes[0, 1].set_title("Sparse MatVecs per Step (Lower = Faster)")
    axes[0, 2].set_title("Wall-Clock Time per Step (ms)")
    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=5, frameon=True, bbox_to_anchor=(0.5, 0.995))
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(results_dir / "online_fair_eveppr_comparison.png", dpi=150)
    plt.close(fig)

    summary = {
        "method": "Online Fair-EvePPR (Proposed)",
        "config": {"n_steps": n_steps, "gamma": gamma, "seed": seed},
        "aggregated": agg.to_dict(orient="records"),
        "hitting_and_spectral": hitting_rows,
    }
    with open(results_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    cols = [
        "regime", "dataset", "method", "mean_iters", "mean_matvecs",
        "mean_gap", "mean_wshift", "mean_time_ms", "speedup_vs_scratch"
    ]
    print(agg[cols].to_string(index=False))
    print("\n=== Cross-Group Hitting Time & Spectral Gap (Weeks 3 & 6) ===")
    print(ht_df[["dataset", "ht_maj_to_min_tT_raw", "ht_maj_to_min_tT_online_fair", "ht_reduction_tT_pct", "lambda2_tT_raw", "lambda2_tT_online_fair"]].to_string(index=False))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark proposed Online Fair-EvePPR on evolving real graphs.")
    parser.add_argument("--n-steps", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_benchmark(n_steps=args.n_steps, gamma=args.gamma, seed=args.seed)
