"""Multi-seed statistical evaluation (10 independent evolution seeds x 10 steps = 100 paired steps)
with 4,000-resample Paired Bootstrap 95% confidence intervals for Online Fair-EvePPR.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fair_eveppr import (
    cross_group_hitting_time,
    google_lambda2_abs,
    optimize_fair_pagerank,
    pagerank_osp,
    pagerank_power_iteration,
    project_simplex_1d,
    warm_start_transition,
)
from run import evolve_graph_sequence, load_real_graph


def paired_bootstrap_ci(x: np.ndarray, n_boot: int = 4000, seed: int = 2026) -> tuple[float, float, float]:
    """Return (mean, ci_low_2.5%, ci_high_97.5%) via paired bootstrap."""
    rng = np.random.default_rng(seed)
    n = len(x)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def run_multiseed(n_seeds: int = 10, n_steps: int = 10, gamma: float = 0.15, base_seed: int = 100) -> dict:
    here = Path(__file__).resolve().parent
    data_root = here.parent / "fair_pagerank" / "data"
    results_dir = here / "results"
    results_dir.mkdir(exist_ok=True)

    # Warm up Numba JIT
    project_simplex_1d(np.array([0.4, 0.6], dtype=np.float64))

    regimes = [
        ("drift_3pct", 0.03, 0.02),
        ("streaming_1pct", 0.01, 0.005),
    ]
    datasets = [("books", 10.0), ("blogs", 10.0), ("mind", 10.0)]

    step_rows = []
    final_ht_rows = []

    for rname, add_f, del_f in regimes:
        for ds, lr in datasets:
            G0, labels = load_real_graph(ds, data_root)
            K = int(labels.max()) + 1
            target_phi = np.full(K, 1.0 / K, dtype=np.float64)
            counts = np.bincount(labels)
            min_g = int(np.argmin(counts))
            maj_g = int(np.argmax(counts))

            # Precompute t=0 once per dataset (identical across evolution seeds)
            P0_seq = evolve_graph_sequence(G0, labels, n_steps=1, add_frac=add_f, del_frac=del_f, seed=base_seed)
            P0 = P0_seq[0]
            pi0_raw, _ = pagerank_power_iteration(P0, gamma=gamma, tol=1e-10)
            init_fair = optimize_fair_pagerank(P0, labels, target_phi, gamma=gamma, lr=lr, max_iter=80, tol=1e-6)

            for s_idx in range(n_seeds):
                seed = base_seed + s_idx
                Ps_raw = evolve_graph_sequence(G0, labels, n_steps=n_steps, add_frac=add_f, del_frac=del_f, seed=seed)

                st_eve = {"P": P0, "pi": pi0_raw}
                st_scr = {"P": init_fair.P_hat, "pi": init_fair.pi}
                st_ws = {"P": init_fair.P_hat, "pi": init_fair.pi}
                st_on = {"P": init_fair.P_hat, "pi": init_fair.pi, "Y": init_fair.Y_adj}

                for t in range(1, n_steps + 1):
                    P_prev_raw, P_cur_raw = Ps_raw[t - 1], Ps_raw[t]
                    raw_norm = max(float(np.linalg.norm(P_cur_raw.data)), 1e-12)

                    # Dynamic-EvePPR
                    t0 = time.perf_counter()
                    pi_e, mv_e = pagerank_osp(st_eve["pi"], P_prev_raw, P_cur_raw, gamma=gamma, eps=1e-8)
                    ms_e = (time.perf_counter() - t0) * 1000.0
                    g_e = np.array([float(pi_e[labels == k].sum()) for k in range(K)])
                    gap_e = float(np.max(np.abs(g_e - target_phi)))
                    st_eve = {"P": P_cur_raw, "pi": pi_e}

                    # Scratch-FairGD
                    t0 = time.perf_counter()
                    r_scr = optimize_fair_pagerank(P_cur_raw, labels, target_phi, gamma=gamma, lr=lr, max_iter=80, tol=1e-6)
                    ms_scr = (time.perf_counter() - t0) * 1000.0
                    jit_scr = float(np.linalg.norm((r_scr.P_hat - st_scr["P"]).data) / raw_norm)
                    st_scr = {"P": r_scr.P_hat, "pi": r_scr.pi}

                    # WarmStart-FairGD
                    t0 = time.perf_counter()
                    Pw_a = warm_start_transition(st_ws["P"], P_cur_raw)
                    r_ws = optimize_fair_pagerank(Pw_a, labels, target_phi, gamma=gamma, lr=lr, max_iter=80, tol=1e-6)
                    ms_ws = (time.perf_counter() - t0) * 1000.0
                    st_ws = {"P": r_ws.P_hat, "pi": r_ws.pi}

                    # Online-Fair-EvePPR
                    t0 = time.perf_counter()
                    Pw_f = warm_start_transition(st_on["P"], P_cur_raw)
                    r_on = optimize_fair_pagerank(
                        Pw_f, labels, target_phi, gamma=gamma, lr=lr, max_iter=80, tol=1e-6,
                        use_osp=True, pi_warm=st_on["pi"], P_prev_for_osp=st_on["P"], Y_warm=st_on["Y"],
                        eps_osp=1e-7, eps_adj=1e-6,
                    )
                    ms_on = (time.perf_counter() - t0) * 1000.0
                    jit_on = float(np.linalg.norm((r_on.P_hat - st_on["P"]).data) / raw_norm)
                    st_on = {"P": r_on.P_hat, "pi": r_on.pi, "Y": r_on.Y_adj}

                    mv_scr = r_scr.primal_matvecs + r_scr.adjoint_matvecs
                    mv_ws = r_ws.primal_matvecs + r_ws.adjoint_matvecs
                    mv_on = r_on.primal_matvecs + r_on.adjoint_matvecs

                    step_rows.append({
                        "regime": rname, "dataset": ds, "seed": seed, "step": t,
                        "gap_eve": gap_e, "gap_scr": r_scr.max_group_gap, "gap_on": r_on.max_group_gap,
                        "mv_scr": mv_scr, "mv_ws": mv_ws, "mv_on": mv_on,
                        "ms_eve": ms_e, "ms_scr": ms_scr, "ms_ws": ms_ws, "ms_on": ms_on,
                        "jit_scr": jit_scr, "jit_on": jit_on,
                        "iters_scr": r_scr.iters, "iters_on": r_on.iters,
                    })

                if rname == "drift_3pct":
                    ht_raw = cross_group_hitting_time(Ps_raw[-1], labels, maj_g, min_g, gamma=gamma)
                    ht_on = cross_group_hitting_time(st_on["P"], labels, maj_g, min_g, gamma=gamma)
                    l2_raw = google_lambda2_abs(Ps_raw[-1], gamma=gamma)
                    l2_on = google_lambda2_abs(st_on["P"], gamma=gamma)
                    final_ht_rows.append({
                        "dataset": ds, "seed": seed,
                        "ht_raw": ht_raw, "ht_on": ht_on,
                        "ht_red_pct": (1.0 - ht_on / max(ht_raw, 1e-12)) * 100.0,
                        "lambda2_raw": l2_raw, "lambda2_on": l2_on,
                    })

    df = pd.DataFrame(step_rows)
    df.to_csv(results_dir / "multiseed_steps.csv", index=False)
    ht_df = pd.DataFrame(final_ht_rows)
    ht_df.to_csv(results_dir / "multiseed_hitting.csv", index=False)

    ci_rows = []
    for (rname, ds), g in df.groupby(["regime", "dataset"], sort=False):
        # Compute paired per-step savings and ratio CIs
        mv_save_pct = (1.0 - g["mv_on"].values / g["mv_scr"].values) * 100.0
        osp_extra_mv_pct = (1.0 - g["mv_on"].values / g["mv_ws"].values) * 100.0
        time_save_pct = (1.0 - g["ms_on"].values / g["ms_scr"].values) * 100.0
        gap_diff_vs_eve = g["gap_on"].values - g["gap_eve"].values

        m_mv, lo_mv, hi_mv = paired_bootstrap_ci(mv_save_pct)
        m_osp, lo_osp, hi_osp = paired_bootstrap_ci(osp_extra_mv_pct)
        m_tm, lo_tm, hi_tm = paired_bootstrap_ci(time_save_pct)
        m_gp, lo_gp, hi_gp = paired_bootstrap_ci(gap_diff_vs_eve)

        speedup_ratio = float(g["ms_scr"].mean() / g["ms_on"].mean())
        mv_ratio = float(g["mv_scr"].mean() / g["mv_on"].mean())

        ci_rows.append({
            "regime": rname, "dataset": ds, "n_paired_steps": int(len(g)),
            "mv_scr_mean": float(g["mv_scr"].mean()),
            "mv_ws_mean": float(g["mv_ws"].mean()),
            "mv_on_mean": float(g["mv_on"].mean()),
            "mv_reduction_x": mv_ratio,
            "mv_save_pct_mean": m_mv, "mv_save_pct_ci_lo": lo_mv, "mv_save_pct_ci_hi": hi_mv,
            "osp_extra_mv_save_pct_mean": m_osp, "osp_extra_mv_save_pct_ci_lo": lo_osp, "osp_extra_mv_save_pct_ci_hi": hi_osp,
            "ms_scr_mean": float(g["ms_scr"].mean()),
            "ms_ws_mean": float(g["ms_ws"].mean()),
            "ms_on_mean": float(g["ms_on"].mean()),
            "speedup_vs_scratch": speedup_ratio,
            "time_save_pct_mean": m_tm, "time_save_pct_ci_lo": lo_tm, "time_save_pct_ci_hi": hi_tm,
            "gap_eve_mean": float(g["gap_eve"].mean()),
            "gap_scr_mean": float(g["gap_scr"].mean()),
            "gap_on_mean": float(g["gap_on"].mean()),
            "gap_diff_vs_eve_mean": m_gp, "gap_diff_vs_eve_ci_lo": lo_gp, "gap_diff_vs_eve_ci_hi": hi_gp,
            "jit_scr_mean": float(g["jit_scr"].mean()),
            "jit_on_mean": float(g["jit_on"].mean()),
        })

    ci_df = pd.DataFrame(ci_rows)
    ci_df.to_csv(results_dir / "multiseed_ci.csv", index=False)

    ht_summary = []
    for ds, g in ht_df.groupby("dataset", sort=False):
        m_red, lo_red, hi_red = paired_bootstrap_ci(g["ht_red_pct"].values)
        ht_summary.append({
            "dataset": ds,
            "n_seeds": int(len(g)),
            "ht_raw_mean": float(g["ht_raw"].mean()),
            "ht_on_mean": float(g["ht_on"].mean()),
            "ht_red_pct_mean": m_red, "ht_red_pct_ci_lo": lo_red, "ht_red_pct_ci_hi": hi_red,
            "lambda2_raw_mean": float(g["lambda2_raw"].mean()),
            "lambda2_on_mean": float(g["lambda2_on"].mean()),
        })
    ht_sum_df = pd.DataFrame(ht_summary)
    ht_sum_df.to_csv(results_dir / "multiseed_hitting_ci.csv", index=False)

    payload = {
        "n_seeds": n_seeds,
        "n_steps": n_steps,
        "gamma": gamma,
        "ci_table": ci_rows,
        "hitting_ci": ht_summary,
    }
    with open(results_dir / "multiseed_summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("=== 10-Seed Paired Bootstrap Summary (100 paired steps each) ===")
    print(ci_df[[
        "regime", "dataset", "mv_reduction_x", "mv_save_pct_mean", "mv_save_pct_ci_lo", "mv_save_pct_ci_hi",
        "osp_extra_mv_save_pct_mean", "speedup_vs_scratch", "gap_on_mean"
    ]].to_string(index=False))
    print("\n=== 10-Seed Cross-Group Hitting Time & |lambda_2| ===")
    print(ht_sum_df.to_string(index=False))
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-seeds", type=int, default=10)
    parser.add_argument("--n-steps", type=int, default=10)
    args = parser.parse_args()
    run_multiseed(n_seeds=args.n_seeds, n_steps=args.n_steps)
