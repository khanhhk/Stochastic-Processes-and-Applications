"""Standardized reproduction runner for NeurIPS 2025:
Haris, Spaeh, Dragazis & Tsourakakis (2025), 'Estimating Hitting Times Locally At Scale'.

Benchmarks all 4 hitting-time estimators (exact-sparse, local-delete / meeting time,
cutoff, and naive Monte Carlo sampling) on bundled real & synthetic graphs, and
verifies exact equivalence with the absorbing-chain fundamental matrix N = (I - Q)^{-1}.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numba
import numpy as np
import pandas as pd

import ht
import networks


@numba.jit(nopython=True)
def _seed_numba(seed: int) -> None:
    random.seed(seed)


def exact_fundamental_matrix_ht(G: nx.Graph, u: int, v: int) -> float:
    """Direct Week-3 fundamental-matrix formula: t = (I - Q)^{-1} 1."""
    nodes = list(G.nodes())
    idx = {node: i for i, node in enumerate(nodes)}
    n = len(nodes)
    A = (nx.to_numpy_array(G, nodelist=nodes, dtype=float) > 0).astype(float)
    P = A / A.sum(axis=1, keepdims=True)
    v_idx = idx[v]
    keep = [i for i in range(n) if i != v_idx]
    Q = P[np.ix_(keep, keep)]
    N = np.linalg.inv(np.eye(n - 1) - Q)
    t = N @ np.ones(n - 1)
    u_pos = keep.index(idx[u])
    return float(t[u_pos])


def second_eigenvalue_modulus(G: nx.Graph) -> float:
    """Compute |lambda_2| of the random-walk transition matrix P (Week 6)."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    M = nx.to_scipy_sparse_array(G, dtype=float).tocsr()
    deg = np.asarray(M.sum(axis=1)).ravel()
    inv_deg = sp.diags(1.0 / deg)
    # Symmetric similarity: D^{1/2} P D^{-1/2} = D^{-1/2} A D^{-1/2}
    d_sqrt_inv = sp.diags(1.0 / np.sqrt(deg))
    S = d_sqrt_inv @ M @ d_sqrt_inv
    vals = spla.eigsh(S, k=min(3, G.number_of_nodes() - 1), which="LA", return_eigenvectors=False)
    vals = np.sort(np.abs(vals))[::-1]
    return float(vals[1]) if len(vals) > 1 else 0.0


def select_pairs(G: nx.Graph, n_pairs: int, seed: int) -> list[tuple[int, int]]:
    rng = np.random.default_rng(seed)
    nodes = list(G.nodes())
    pairs: list[tuple[int, int]] = []
    seen = set()
    while len(pairs) < n_pairs:
        u, v = rng.choice(nodes, size=2, replace=False)
        pair = (int(u), int(v))
        if pair not in seen:
            seen.add(pair)
            pairs.append(pair)
    return pairs


def run_benchmark(seed: int = 42, n_pairs: int = 10, n_walks: int = 2000, cutoff_len: int = 200) -> dict:
    here = Path(__file__).resolve().parent
    os.chdir(here)
    results_dir = here / "results"
    results_dir.mkdir(exist_ok=True)

    graph_specs = [
        ("karate-club", {"graph_type": "karate-club"}),
        ("football", {"graph_type": "football"}),
        ("facebook-small", {"graph_type": "facebook-small"}),
        ("communities-500", {
            "graph_type": "communities",
            "n": 500,
            "communities_inter_p": 0.05,
            "communities_intra_p": 0.6,
            "seed": seed,
        }),
        ("facebook", {"graph_type": "facebook"}),
    ]

    # Warm up Numba JIT once before timing
    G_warm = networks.get_graph("karate-club")
    _seed_numba(seed)
    ht.estimate_local_ht(G_warm, 0, 1, num_random_walks=10, max_len=50)
    ht.ht_via_cutoff(G_warm, 0, 1, num_random_walks=10, max_len=50)
    ht.sampling_ht(G_warm, 0, 1, num_random_walks=10)

    rows = []
    graph_meta = {}
    fundamental_check = {}

    for name, spec in graph_specs:
        G = networks.get_graph(**spec)
        n_nodes = G.number_of_nodes()
        n_edges = G.number_of_edges()
        lam2 = second_eigenvalue_modulus(G)
        graph_meta[name] = {
            "nodes": n_nodes,
            "edges": n_edges,
            "lambda2_abs": round(lam2, 6),
            "spectral_gap": round(1.0 - lam2, 6),
        }

        pairs = select_pairs(G, n_pairs=n_pairs, seed=seed + len(rows))
        # Verify Week-3 fundamental matrix on karate-club & football
        if name in ("karate-club", "football"):
            u0, v0 = pairs[0]
            h_fund = exact_fundamental_matrix_ht(G, u0, v0)
            h_sp = float(ht.exact_ht(G, u0, v0, sparse=True))
            fundamental_check[name] = {
                "pair": [u0, v0],
                "fundamental_matrix_ht": h_fund,
                "exact_sparse_ht": h_sp,
                "abs_diff": abs(h_fund - h_sp),
            }

        # For large graphs (facebook, 4039 nodes), naive sampling with 2000 walks is slow;
        # still run with 200 walks for fair runtime/sample comparison, or full n_walks on others.
        walks_sampling = 200 if n_nodes >= 2000 else n_walks
        max_len_local = 50000

        for pair_id, (u, v) in enumerate(pairs):
            t0 = time.perf_counter()
            h_exact = float(ht.exact_ht(G, u, v, sparse=True))
            t_exact = time.perf_counter() - t0
            rows.append({
                "graph": name,
                "pair_id": pair_id,
                "u": u,
                "v": v,
                "algorithm": "exact-sparse",
                "estimate": h_exact,
                "exact": h_exact,
                "rel_error": 0.0,
                "samples": 0,
                "time_ms": t_exact * 1000.0,
            })

            _seed_numba(seed * 1000 + pair_id * 10 + 1)
            h_loc, s_loc, t_loc = ht.estimate_local_ht(
                G, u, v, num_random_walks=n_walks, max_len=max_len_local
            )
            rows.append({
                "graph": name,
                "pair_id": pair_id,
                "u": u,
                "v": v,
                "algorithm": "local-delete",
                "estimate": float(h_loc),
                "exact": h_exact,
                "rel_error": abs(float(h_loc) - h_exact) / max(h_exact, 1e-12),
                "samples": int(s_loc),
                "time_ms": float(t_loc) * 1000.0,
            })

            _seed_numba(seed * 1000 + pair_id * 10 + 2)
            h_cut, s_cut, t_cut = ht.ht_via_cutoff(
                G, u, v, num_random_walks=n_walks, max_len=cutoff_len
            )
            rows.append({
                "graph": name,
                "pair_id": pair_id,
                "u": u,
                "v": v,
                "algorithm": "cutoff",
                "estimate": float(h_cut),
                "exact": h_exact,
                "rel_error": abs(float(h_cut) - h_exact) / max(h_exact, 1e-12),
                "samples": int(s_cut),
                "time_ms": float(t_cut) * 1000.0,
            })

            _seed_numba(seed * 1000 + pair_id * 10 + 3)
            h_samp, s_samp, t_samp = ht.sampling_ht(
                G, u, v, num_random_walks=walks_sampling
            )
            rows.append({
                "graph": name,
                "pair_id": pair_id,
                "u": u,
                "v": v,
                "algorithm": "sampling",
                "estimate": float(h_samp),
                "exact": h_exact,
                "rel_error": abs(float(h_samp) - h_exact) / max(h_exact, 1e-12),
                "samples": int(s_samp),
                "time_ms": float(t_samp) * 1000.0,
            })

    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "benchmark.csv", index=False)

    agg = (
        df.groupby(["graph", "algorithm"], sort=False)
        .agg(
            mean_rel_error=("rel_error", "mean"),
            median_rel_error=("rel_error", "median"),
            mean_samples=("samples", "mean"),
            mean_time_ms=("time_ms", "mean"),
            mean_exact_ht=("exact", "mean"),
        )
        .reset_index()
    )
    agg.to_csv(results_dir / "summary_table.csv", index=False)

    # Diagnostic plot: relative error & walk samples across graphs
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    algos = ["local-delete", "cutoff", "sampling"]
    colors = {"local-delete": "#0f766e", "cutoff": "#d97706", "sampling": "#64748b"}
    graphs = [g[0] for g in graph_specs]
    x = np.arange(len(graphs))
    width = 0.25

    for idx_a, algo in enumerate(algos):
        sub = agg[agg["algorithm"] == algo].set_index("graph").reindex(graphs)
        axes[0].bar(x + (idx_a - 1) * width, sub["mean_rel_error"] * 100.0, width, label=algo, color=colors[algo])
        axes[1].bar(x + (idx_a - 1) * width, sub["mean_samples"], width, label=algo, color=colors[algo])

    axes[0].set_title("Mean Relative Error (%) vs Exact Hitting Time")
    axes[0].set_ylabel("MRE (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(graphs, rotation=20, ha="right")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].set_title("Mean Random-Walk Steps Sampled (Log Scale)")
    axes[1].set_ylabel("Total steps sampled")
    axes[1].set_yscale("log")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(graphs, rotation=20, ha="right")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(results_dir / "hitting_time_comparison.png", dpi=150)
    plt.close(fig)

    summary = {
        "paper": "Haris, Spaeh, Dragazis & Tsourakakis (2025) - NeurIPS 2025",
        "config": {
            "seed": seed,
            "n_pairs": n_pairs,
            "n_walks": n_walks,
            "cutoff_len": cutoff_len,
        },
        "graphs": graph_meta,
        "fundamental_matrix_verification": fundamental_check,
        "aggregated": agg.to_dict(orient="records"),
    }
    with open(results_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(agg.to_string(index=False))
    print("\nFundamental-matrix verification:", json.dumps(fundamental_check, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reproduce NeurIPS 2025 Hitting Time benchmarks.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-pairs", type=int, default=10)
    parser.add_argument("--n-walks", type=int, default=2000)
    parser.add_argument("--cutoff-len", type=int, default=200)
    args = parser.parse_args()
    run_benchmark(
        seed=args.seed,
        n_pairs=args.n_pairs,
        n_walks=args.n_walks,
        cutoff_len=args.cutoff_len,
    )
