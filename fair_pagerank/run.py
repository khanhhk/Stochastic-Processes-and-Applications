"""Standardized reproduction runner for WSDM 2026:
Wang, Zhou & Gionis (2026), 'Fairness-aware PageRank via Edge Reweighting'.

Benchmarks FairGD (phi-fair PageRank) and GroupAdaptGD (group-adapted fair PageRank)
under both C(P) (simplex support constraint) and C'(P) (box + simplex constraint)
on bundled real networks (books, blogs, mind, soc-political-retweet).
Also computes Markov-chain diagnostics directly tied to Weeks 1 & 6:
  - stationary equation residual ||pi G_hat - pi||_1
  - PageRank L1 shift ||pi_hat - pi_0||_1 and Spearman rank correlation
  - transition matrix relative Frobenius shift ||P_hat - P_0||_F / ||P_0||_F
  - second largest eigenvalue modulus |lambda_2| of the Google matrix (convergence rate)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.stats import spearmanr

from fairGD import FairGD
from utility import dataloader


def google_stationary_residual(P: sp.csr_array, pi: np.ndarray, gamma: float = 0.15) -> float:
    """Verify Week-6 stationary equation: pi = (1-gamma)(pi P + sink_mass * v) + gamma * v."""
    N = P.shape[0]
    row_sum = np.asarray(P.sum(axis=1)).ravel()
    is_sink = row_sum == 0
    v = np.full(N, 1.0 / N, dtype=np.float64)
    pi_next = (1.0 - gamma) * (pi @ P + float(pi[is_sink].sum()) * v) + gamma * v
    return float(np.abs(pi_next - pi).sum())


def google_second_eigenvalue_abs(P: sp.csr_array, gamma: float = 0.15) -> float:
    """Estimate |lambda_2| of the Google transition matrix G = (1-gamma) P_stoch + gamma 1 v^T."""
    N = P.shape[0]
    row_sum = np.asarray(P.sum(axis=1)).ravel()
    is_sink = row_sum == 0
    v = np.full(N, 1.0 / N, dtype=np.float64)

    # Left multiplication x -> x G as a LinearOperator on P^T
    P_T = P.T.tocsr()

    def matvec(x: np.ndarray) -> np.ndarray:
        sink_mass = float(x[is_sink].sum())
        total_mass = float(x.sum())
        return (1.0 - gamma) * (P_T @ x + sink_mass * v) + gamma * total_mass * v

    op = spla.LinearOperator((N, N), matvec=matvec, dtype=np.float64)
    try:
        vals = spla.eigs(op, k=2, which="LM", tol=1e-6, maxiter=2000, return_eigenvectors=False)
        mods = np.sort(np.abs(vals))[::-1]
        return float(mods[1]) if len(mods) > 1 else 0.0
    except Exception:
        return float("nan")


def run_benchmark(gamma: float = 0.15, max_iter: int = 80) -> dict:
    here = Path(__file__).resolve().parent
    os.chdir(here)
    results_dir = here / "results"
    results_dir.mkdir(exist_ok=True)

    dataset_specs = [
        ("books", 10.0, 10.0),
        ("blogs", 10.0, 10.0),
        ("mind", 10.0, 10.0),
        ("soc-political-retweet", 100.0, 100.0),
    ]

    method_specs = [
        ("FairGD_C", False, False, None),
        ("FairGD_Cprime", False, 0.5, 0.1),
        ("GroupAdaptGD_C", True, False, None),
        ("GroupAdaptGD_Cprime", True, 0.5, 0.1),
    ]

    rows = []
    dataset_meta = {}

    for ds, lr_fpr, lr_cfpr in dataset_specs:
        G = dataloader(ds)
        base = FairGD(G)
        pr0 = base.pagerank(gamma=gamma, max_iter=200, tol=1e-9)
        g0 = np.array([float(pr0[base.labels == k].sum()) for k in range(base.n_labels)])
        target = {k: 1.0 / base.n_labels for k in range(base.n_labels)}
        target_vec = np.array([target[k] for k in range(base.n_labels)])
        init_loss = float(np.mean((g0 - target_vec) ** 2))
        # Also compute initial group-adapted loss (the exact objective of GroupAdaptGD)
        init_adapted_terms = []
        for l_idx in range(base.n_labels):
            rv_l = np.where(base.labels == l_idx, 1.0 / base.labels_cnt[l_idx], 0.0)
            pr_l0 = base.pagerank(gamma=gamma, personalization=rv_l, max_iter=200, tol=1e-9)
            for k_idx in range(base.n_labels):
                init_adapted_terms.append((float(pr_l0[base.labels == k_idx].sum()) - target_vec[k_idx]) ** 2)
        init_adapted_loss = float(np.mean(init_adapted_terms))
        init_res = google_stationary_residual(base.P, pr0, gamma=gamma)
        lam2_init = google_second_eigenvalue_abs(base.P, gamma=gamma)

        dataset_meta[ds] = {
            "nodes": int(base.N),
            "edges": int(base.P.nnz),
            "n_groups": int(base.n_labels),
            "group_sizes": {int(k): int(v) for k, v in base.labels_cnt.items()},
            "init_group_pr": [round(float(x), 6) for x in g0],
            "target_phi": [round(float(x), 6) for x in target_vec],
            "init_loss": init_loss,
            "init_adapted_loss": init_adapted_loss,
            "init_stationary_residual": init_res,
            "init_lambda2_abs": round(lam2_init, 6) if np.isfinite(lam2_init) else None,
        }

        for mname, adapt, delta, eps_box in method_specs:
            lr = lr_cfpr if adapt else lr_fpr
            fgd = FairGD(G)
            t0 = time.perf_counter()
            if adapt:
                _, loss_hist, wdiff_hist = fgd.run_cfpr(
                    targets=target,
                    gamma=gamma,
                    lr=lr,
                    max_iter=max_iter,
                    tol=1e-7,
                    delta=delta,
                    epsilon=eps_box,
                    verbose=False,
                )
            else:
                _, loss_hist, wdiff_hist = fgd.run_fpr(
                    targets=target,
                    gamma=gamma,
                    lr=lr,
                    max_iter=max_iter,
                    tol=1e-7,
                    delta=delta,
                    epsilon=eps_box,
                    verbose=False,
                )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            pr_new = fgd.pagerank(gamma=gamma, max_iter=200, tol=1e-9)
            g_new = np.array([float(pr_new[fgd.labels == k].sum()) for k in range(fgd.n_labels)])
            final_loss = float(np.mean((g_new - target_vec) ** 2))
            max_group_gap = float(np.max(np.abs(g_new - target_vec)))
            adapted_terms = []
            for l_idx in range(fgd.n_labels):
                rv_l = np.where(fgd.labels == l_idx, 1.0 / fgd.labels_cnt[l_idx], 0.0)
                pr_l = fgd.pagerank(gamma=gamma, personalization=rv_l, max_iter=200, tol=1e-9)
                for k_idx in range(fgd.n_labels):
                    adapted_terms.append((float(pr_l[fgd.labels == k_idx].sum()) - target_vec[k_idx]) ** 2)
            final_adapted_loss = float(np.mean(adapted_terms))
            obj_init = init_adapted_loss if adapt else init_loss
            obj_final = final_adapted_loss if adapt else final_loss
            pr_l1_shift = float(np.abs(pr_new - pr0).sum())
            spearman_pr = float(spearmanr(pr0, pr_new).statistic)

            # Exact Frobenius shift relative to P_0
            init_norm = float(np.linalg.norm(base.P.data))
            w_shift = float(np.linalg.norm((fgd.P - base.P).data) / max(init_norm, 1e-12))

            # Verify Markov validity of learned P_hat
            row_sums = np.asarray(fgd.P.sum(axis=1)).ravel()
            non_sink = row_sums > 0
            max_row_err = float(np.max(np.abs(row_sums[non_sink] - 1.0))) if non_sink.any() else 0.0
            min_entry = float(fgd.P.data.min()) if fgd.P.nnz > 0 else 0.0
            stat_res = google_stationary_residual(fgd.P, pr_new, gamma=gamma)
            lam2_new = google_second_eigenvalue_abs(fgd.P, gamma=gamma)

            nz_iters = np.where(loss_hist > 0)[0]
            n_iters = int(nz_iters[-1] + 1) if len(nz_iters) > 0 else 1

            rows.append({
                "dataset": ds,
                "method": mname,
                "lr": lr,
                "iters": n_iters,
                "init_loss": obj_init,
                "final_loss": obj_final,
                "uniform_loss": final_loss,
                "adapted_loss": final_adapted_loss,
                "loss_reduction_pct": (1.0 - obj_final / max(obj_init, 1e-12)) * 100.0,
                "max_group_gap": max_group_gap,
                "weight_shift_frob": w_shift,
                "pr_l1_shift": pr_l1_shift,
                "spearman_pr": spearman_pr,
                "lambda2_init": lam2_init,
                "lambda2_new": lam2_new,
                "stationary_residual": stat_res,
                "max_row_sum_err": max_row_err,
                "min_P_entry": min_entry,
                "time_ms": elapsed_ms,
            })

    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "benchmark.csv", index=False)

    # Diagnostic plot: fairness gap & weight shift across datasets and methods
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    datasets = [d[0] for d in dataset_specs]
    methods = [m[0] for m in method_specs]
    colors = {
        "FairGD_C": "#0f766e",
        "FairGD_Cprime": "#2dd4bf",
        "GroupAdaptGD_C": "#1d4ed8",
        "GroupAdaptGD_Cprime": "#93c5fd",
    }
    x = np.arange(len(datasets))
    width = 0.19

    for idx_m, m in enumerate(methods):
        sub = df[df["method"] == m].set_index("dataset").reindex(datasets)
        axes[0].bar(x + (idx_m - 1.5) * width, sub["max_group_gap"], width, label=m, color=colors[m])
        axes[1].bar(x + (idx_m - 1.5) * width, sub["weight_shift_frob"], width, label=m, color=colors[m])

    axes[0].set_title("Max Group Fairness Gap |PR_g - phi_g| After Reweighting")
    axes[0].set_ylabel("Max group gap")
    axes[0].set_yscale("log")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(datasets, rotation=15, ha="right")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].set_title("Relative Transition Matrix Shift ||P_hat - P_0||_F / ||P_0||_F")
    axes[1].set_ylabel("Relative Frobenius shift")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(datasets, rotation=15, ha="right")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(results_dir / "fair_pagerank_comparison.png", dpi=150)
    plt.close(fig)

    summary = {
        "paper": "Wang, Zhou & Gionis (2026) - WSDM 2026",
        "config": {"gamma": gamma, "max_iter": max_iter},
        "datasets": dataset_meta,
        "results": rows,
    }
    with open(results_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    cols = [
        "dataset", "method", "iters", "init_loss", "final_loss",
        "max_group_gap", "weight_shift_frob", "spearman_pr", "lambda2_init", "lambda2_new", "time_ms"
    ]
    print(df[cols].to_string(index=False))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reproduce WSDM 2026 Fair PageRank benchmarks.")
    parser.add_argument("--gamma", type=float, default=0.15)
    parser.add_argument("--max-iter", type=int, default=80)
    args = parser.parse_args()
    run_benchmark(gamma=args.gamma, max_iter=args.max_iter)
