"""Generate publication-grade vector PDF figures and verified LaTeX macro tables
for v2_markov_chains/Report/ directly from the saved experimental CSV/JSON outputs.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/home/khanhhk/VNPTAI/spa/v2_markov_chains")
CODE = ROOT / "code"
REPORT = ROOT / "Report"
IMG_DIR = REPORT / "images"
DATA_DIR = REPORT / "data"


def vn_num(val: float, digits: int = 2) -> str:
    """Format number with Vietnamese decimal comma for text mode."""
    return f"{val:.{digits}f}".replace(".", ",")


def vn_int(val: float) -> str:
    """Format integer with Vietnamese thousands dot."""
    return f"{int(round(val)):,}".replace(",", ".")


def vn_sci(val: float, digits: int = 2) -> str:
    """Format scientific notation cleanly for LaTeX math mode."""
    if val == 0:
        return "0"
    exp = int(np.floor(np.log10(abs(val))))
    mant = val / (10.0 ** exp)
    m_str = f"{mant:.{digits}f}".replace(".", "{,}")
    return f"{m_str}\\times 10^{{{exp}}}"


def export_html_to_pdf(html_path: Path, pdf_path: Path) -> None:
    cmd = [
        "google-chrome",
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        "--print-to-pdf-no-header",
        f"--print-to-pdf={pdf_path}",
        f"file://{html_path}",
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def set_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.8,
        "grid.color": "#cbd5e1",
        "grid.alpha": 0.5,
        "legend.frameon": True,
        "legend.edgecolor": "#cbd5e1",
        "pdf.fonttype": 42,
    })


def build_figures() -> None:
    set_pub_style()
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Chrome vector SVG -> PDF diagrams
    export_html_to_pdf(CODE / "four_papers_map.html", IMG_DIR / "four_papers_map.pdf")
    export_html_to_pdf(CODE / "online_fair_eveppr_arch.html", IMG_DIR / "online_fair_eveppr_arch.pdf")

    # 2. Hitting Time (NeurIPS 2025)
    ht_df = pd.read_csv(CODE / "hitting_time/results/summary_table.csv")
    graphs = ["karate-club", "football", "facebook-small", "communities-500", "facebook"]
    algos = [("local-delete", "Local-Delete (NeurIPS'25)", "#0f766e"),
             ("cutoff", "Cutoff", "#d97706"),
             ("sampling", "Monte Carlo Sampling", "#64748b")]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    x = np.arange(len(graphs))
    w = 0.25
    for idx, (a, lab, col) in enumerate(algos):
        sub = ht_df[ht_df["algorithm"] == a].set_index("graph").reindex(graphs)
        axes[0].bar(x + (idx - 1) * w, sub["mean_rel_error"] * 100.0, w, label=lab, color=col)
        axes[1].bar(x + (idx - 1) * w, sub["mean_samples"], w, label=lab, color=col)
    axes[0].set_title("Mean Relative Error (%) vs Exact Hitting Time")
    axes[0].set_ylabel("MRE (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(graphs, rotation=16, ha="right")
    axes[0].grid(axis="y")
    axes[1].set_title("Random-Walk Steps Sampled (Log Scale)")
    axes[1].set_ylabel("Mean steps sampled")
    axes[1].set_yscale("log")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(graphs, rotation=16, ha="right")
    axes[1].grid(axis="y")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(IMG_DIR / "hitting_time_benchmark.pdf", bbox_inches="tight")
    plt.close(fig)

    # 3. Fair PageRank (WSDM 2026)
    fp_df = pd.read_csv(CODE / "fair_pagerank/results/benchmark.csv")
    fp_ds = ["books", "blogs", "mind", "soc-political-retweet"]
    fp_methods = [
        ("FairGD_C", "FairGD C(P)", "#0f766e"),
        ("FairGD_Cprime", "FairGD C'(P)", "#2dd4bf"),
        ("GroupAdaptGD_C", "GroupAdaptGD C(P)", "#1d4ed8"),
        ("GroupAdaptGD_Cprime", "GroupAdaptGD C'(P)", "#93c5fd"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    x = np.arange(len(fp_ds))
    w = 0.19
    for idx, (m, lab, col) in enumerate(fp_methods):
        sub = fp_df[fp_df["method"] == m].set_index("dataset").reindex(fp_ds)
        axes[0].bar(x + (idx - 1.5) * w, sub["final_loss"], w, label=lab, color=col)
        axes[1].bar(x + (idx - 1.5) * w, sub["weight_shift_frob"], w, label=lab, color=col)
    axes[0].set_title("Final Objective Fairness Loss (Log Scale)")
    axes[0].set_ylabel("MSE loss")
    axes[0].set_yscale("log")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["books", "blogs", "mind", "retweet"], rotation=10)
    axes[0].grid(axis="y")
    axes[1].set_title("Relative Transition Matrix Shift")
    axes[1].set_ylabel(r"$\|\hat{P} - P_0\|_F / \|P_0\|_F$")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["books", "blogs", "mind", "retweet"], rotation=10)
    axes[1].grid(axis="y")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(IMG_DIR / "fair_pagerank_benchmark.pdf", bbox_inches="tight")
    plt.close(fig)

    # 4. EvePPR (WWW 2023) & MDPMix (ICML 2023) side-by-side or individual
    eve_df = pd.read_csv(CODE / "eveppr/results/benchmark.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    sub1 = eve_df[eve_df["scenario"] == "mathoverflow_dense_h"]
    for m, lab, col, mk in [
        ("PowerIteration", "Power Iteration (Exact)", "#64748b", "o"),
        ("OSP-only", "OSP (Offset Propagation)", "#0f766e", "s"),
        ("EvePPR-APP", "EvePPR-APP (OSP + GS)", "#d97706", "^"),
    ]:
        sm = sub1[sub1["method"] == m]
        axes[0].plot(sm["step"], sm["time_ms"], marker=mk, label=lab, color=col, linewidth=2)
    axes[0].set_title("sx-mathoverflow (24,818 nodes): Update Time (Dense h)")
    axes[0].set_xlabel("Evolution snapshot t")
    axes[0].set_ylabel("Runtime (ms)")
    axes[0].legend(fontsize=8.2)
    axes[0].grid(True)

    sub_oh = eve_df[eve_df["scenario"] == "mathoverflow_onehot"]
    for m, lab, col, mk in [
        ("EvePPR", "EvePPR (One-Hot)", "#0f766e", "s"),
        ("EvePPR-APP", "EvePPR-APP (One-Hot)", "#d97706", "^"),
    ]:
        sm = sub_oh[sub_oh["method"] == m]
        axes[1].plot(sm["step"], sm["l2_error"], marker=mk, label=lab, color=col, linewidth=2)
    sm_d = sub1[sub1["method"] == "EvePPR-APP"]
    axes[1].plot(sm_d["step"], sm_d["l2_error"], marker="d", linestyle="--", label="EvePPR-APP (Dense h)", color="#1d4ed8", linewidth=2)
    axes[1].set_title("sx-mathoverflow: L2 Tracking Error vs Exact PI")
    axes[1].set_xlabel("Evolution snapshot t")
    axes[1].set_ylabel("L2 error")
    axes[1].set_yscale("log")
    axes[1].legend(fontsize=8.2)
    axes[1].grid(True)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "eveppr_benchmark.pdf", bbox_inches="tight")
    plt.close(fig)

    # 5. MDPMix (ICML 2023)
    mdp_df = pd.read_csv(CODE / "mdpmix/results/summary_table.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for r_idx, (rname, title) in enumerate([
        ("fast_mixing_K3_S12", "Fast Mixing (K=3, S=12, max t_mix=4)"),
        ("slow_mixing_K4_S15", "Slow Mixing (K=4, S=15, max t_mix=6)"),
    ]):
        sub = mdp_df[mdp_df["regime"] == rname]
        ax = axes[r_idx]
        ax.plot(sub["horizon"], sub["acc_subspace_em"] * 100, marker="s", color="#1d4ed8", lw=2.2, label="Subspace + EM (ICML'23)")
        ax.plot(sub["horizon"], sub["acc_subspace"] * 100, marker="o", color="#0f766e", lw=2.0, label="Subspace Spectral Cluster")
        ax.plot(sub["horizon"], sub["acc_noproj"] * 100, marker="x", ls="--", color="#64748b", lw=1.7, label="No-Subspace Cluster")
        ax.plot(sub["horizon"], sub["acc_random_em"] * 100, marker="^", ls=":", color="#d97706", lw=2.0, label="Random-Init EM")
        ax.set_title(title)
        ax.set_xlabel("Trajectory length H")
        ax.set_ylabel("Clustering accuracy (%)")
        ax.set_ylim(20, 105)
        ax.grid(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(IMG_DIR / "mdpmix_benchmark.pdf", bbox_inches="tight")
    plt.close(fig)

    # 6. Proposed Online Fair-EvePPR: 10-Seed Multi-Seed Chart + Hitting-Time / Spectral Trade-off
    ci_df = pd.read_csv(CODE / "proposed/results/multiseed_ci.csv")
    ht_ci = pd.read_csv(CODE / "proposed/results/multiseed_hitting_ci.csv")

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.8))
    ds_list = ["books", "blogs", "mind"]
    x = np.arange(len(ds_list))
    w = 0.25

    # Panel A: Streaming 1% MatVec comparison (Scratch vs WarmStart vs Online Fair-EvePPR)
    s1 = ci_df[ci_df["regime"] == "streaming_1pct"].set_index("dataset").reindex(ds_list)
    axes[0].bar(x - w, s1["mv_scr_mean"], w, label="Scratch-FairGD", color="#dc2626")
    axes[0].bar(x, s1["mv_ws_mean"], w, label="WarmStart-FairGD", color="#d97706")
    axes[0].bar(x + w, s1["mv_on_mean"], w, label="Online-Fair-EvePPR", color="#0f766e")
    axes[0].set_title("Streaming 1%: Mean Sparse MatVecs\n(10 Seeds × 10 Steps)")
    axes[0].set_ylabel("Primal + Adjoint MatVecs")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(ds_list)
    axes[0].legend(fontsize=7.8)
    axes[0].grid(axis="y")

    # Panel B: Speedup over Scratch-FairGD across both dynamic regimes
    s3 = ci_df[ci_df["regime"] == "drift_3pct"].set_index("dataset").reindex(ds_list)
    axes[1].bar(x - 0.17, s3["speedup_vs_scratch"], 0.34, label="Drift 3% / step", color="#1d4ed8")
    axes[1].bar(x + 0.17, s1["speedup_vs_scratch"], 0.34, label="Streaming 1% / step", color="#0f766e")
    axes[1].axhline(1.0, color="#64748b", ls="--", lw=1.1)
    for i, ds in enumerate(ds_list):
        axes[1].text(i - 0.17, s3.loc[ds, "speedup_vs_scratch"] + 0.12, f"{s3.loc[ds, 'speedup_vs_scratch']:.2f}x", ha="center", fontsize=8, fontweight="bold", color="#1e3a8a")
        axes[1].text(i + 0.17, s1.loc[ds, "speedup_vs_scratch"] + 0.12, f"{s1.loc[ds, 'speedup_vs_scratch']:.2f}x", ha="center", fontsize=8, fontweight="bold", color="#0f766e")
    axes[1].set_title("Wall-Clock Speedup vs Scratch-FairGD\n(10 Seeds × 10 Steps)")
    axes[1].set_ylabel("Speedup factor (×)")
    axes[1].set_ylim(0, 6.2)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(ds_list)
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y")

    # Panel C: Cross-Group Hitting Time Reduction (with 95% Bootstrap CI) & |lambda_2| shift
    ht_i = ht_ci.set_index("dataset").reindex(ds_list)
    yerr_lo = ht_i["ht_red_pct_mean"] - ht_i["ht_red_pct_ci_lo"]
    yerr_hi = ht_i["ht_red_pct_ci_hi"] - ht_i["ht_red_pct_mean"]
    bars = axes[2].bar(x, ht_i["ht_red_pct_mean"], 0.5, color="#0f766e", alpha=0.9,
                       yerr=[yerr_lo, yerr_hi], capsize=4, error_kw={"ecolor": "#0f172a", "lw": 1.2})
    for i, ds in enumerate(ds_list):
        dl2 = ht_i.loc[ds, "lambda2_on_mean"] - ht_i.loc[ds, "lambda2_raw_mean"]
        axes[2].text(i, ht_i.loc[ds, "ht_red_pct_mean"] + 2.5,
                     f"−{ht_i.loc[ds, 'ht_red_pct_mean']:.1f}%\n(Δ|λ₂|=+{dl2:.3f})",
                     ha="center", fontsize=7.8, color="#0f172a")
    axes[2].set_title("Cross-Group Hitting Time Reduction\n(95% CI & Spectral Shift Δ|λ₂|)")
    axes[2].set_ylabel("Hitting-time reduction (%)")
    axes[2].set_ylim(0, 84)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(ds_list)
    axes[2].grid(axis="y")

    plt.tight_layout()
    plt.savefig(IMG_DIR / "online_fair_eveppr_multiseed.pdf", bbox_inches="tight")
    plt.close(fig)


def build_latex_macros() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ht_sum = json.load(open(CODE / "hitting_time/results/summary.json"))
    ht_tab = pd.read_csv(CODE / "hitting_time/results/summary_table.csv")
    fp_tab = pd.read_csv(CODE / "fair_pagerank/results/benchmark.csv")
    eve_tab = pd.read_csv(CODE / "eveppr/results/summary_table.csv")
    mdp_tab = pd.read_csv(CODE / "mdpmix/results/summary_table.csv")
    ci_df = pd.read_csv(CODE / "proposed/results/multiseed_ci.csv")
    ht_ci = pd.read_csv(CODE / "proposed/results/multiseed_hitting_ci.csv")
    prop_1s = pd.read_csv(CODE / "proposed/results/summary_table.csv")

    lines = ["% Auto-generated from verified experiment results in v2_markov_chains/code/\n"]

    # Hitting time macros
    def ht_val(g, a, col):
        return float(ht_tab[(ht_tab["graph"] == g) & (ht_tab["algorithm"] == a)][col].iloc[0])

    lines.append(f"\\newcommand{{\\HTKarateDiff}}{{{vn_sci(ht_sum['fundamental_matrix_verification']['karate-club']['abs_diff'], 2)}}}")
    lines.append(f"\\newcommand{{\\HTFootballDiff}}{{{vn_sci(ht_sum['fundamental_matrix_verification']['football']['abs_diff'], 2)}}}")
    lines.append(f"\\newcommand{{\\HTFbLocalMRE}}{{{vn_num(ht_val('facebook', 'local-delete', 'mean_rel_error') * 100, 2)}}}")
    lines.append(f"\\newcommand{{\\HTFbCutoffMRE}}{{{vn_num(ht_val('facebook', 'cutoff', 'mean_rel_error') * 100, 2)}}}")
    lines.append(f"\\newcommand{{\\HTFbSampMRE}}{{{vn_num(ht_val('facebook', 'sampling', 'mean_rel_error') * 100, 2)}}}")
    lines.append(f"\\newcommand{{\\HTFbExactMean}}{{{vn_int(ht_val('facebook', 'exact-sparse', 'mean_exact_ht'))}}}")
    lines.append(f"\\newcommand{{\\HTComLocalMRE}}{{{vn_num(ht_val('communities-500', 'local-delete', 'mean_rel_error') * 100, 2)}}}")
    com_ratio = ht_val("communities-500", "sampling", "mean_samples") / ht_val("communities-500", "local-delete", "mean_samples")
    lines.append(f"\\newcommand{{\\HTComSampleRatio}}{{{vn_num(com_ratio, 1)}}}")

    # Fair PageRank macros
    def fp_val(d, m, col):
        return float(fp_tab[(fp_tab["dataset"] == d) & (fp_tab["method"] == m)][col].iloc[0])

    lines.append(f"\\newcommand{{\\FPBooksLoss}}{{{vn_sci(fp_val('books', 'FairGD_C', 'final_loss'), 2)}}}")
    lines.append(f"\\newcommand{{\\FPBlogsLoss}}{{{vn_sci(fp_val('blogs', 'FairGD_C', 'final_loss'), 2)}}}")
    lines.append(f"\\newcommand{{\\FPBlogsWShift}}{{{vn_num(fp_val('blogs', 'FairGD_C', 'weight_shift_frob') * 100, 2)}}}")
    lines.append(f"\\newcommand{{\\FPBlogsSpearman}}{{{vn_num(fp_val('blogs', 'FairGD_C', 'spearman_pr'), 4)}}}")
    lines.append(f"\\newcommand{{\\FPMindLoss}}{{{vn_sci(fp_val('mind', 'FairGD_C', 'final_loss'), 2)}}}")
    lines.append(f"\\newcommand{{\\FPMindWShift}}{{{vn_num(fp_val('mind', 'FairGD_C', 'weight_shift_frob') * 100, 2)}}}")
    lines.append(f"\\newcommand{{\\FPRetweetRed}}{{{vn_num(fp_val('soc-political-retweet', 'FairGD_Cprime', 'loss_reduction_pct'), 1)}}}")

    # EvePPR macros
    def eve_val(sc, m, col):
        return float(eve_tab[(eve_tab["scenario"] == sc) & (eve_tab["method"] == m)][col].iloc[0])

    lines.append(f"\\newcommand{{\\EveOnehotLTwo}}{{{vn_sci(eve_val('mathoverflow_onehot', 'EvePPR', 'mean_l2_error'), 2)}}}")
    lines.append(f"\\newcommand{{\\EveAppOnehotLTwo}}{{{vn_sci(eve_val('mathoverflow_onehot', 'EvePPR-APP', 'mean_l2_error'), 2)}}}")
    lines.append(f"\\newcommand{{\\EveOspSpeedup}}{{{vn_num(eve_val('mathoverflow_dense_h', 'OSP-only', 'mean_speedup'), 2)}}}")
    lines.append(f"\\newcommand{{\\EveAppSpeedup}}{{{vn_num(eve_val('mathoverflow_dense_h', 'EvePPR-APP', 'mean_speedup'), 2)}}}")

    # MDPMix macros
    def mdp_val(r, h, col):
        return float(mdp_tab[(mdp_tab["regime"] == r) & (mdp_tab["horizon"] == h)][col].iloc[0])

    lines.append(f"\\newcommand{{\\MDPFastSubEMForty}}{{{vn_num(mdp_val('fast_mixing_K3_S12', 40, 'acc_subspace_em') * 100, 1)}}}")
    lines.append(f"\\newcommand{{\\MDPFastRandEMForty}}{{{vn_num(mdp_val('fast_mixing_K3_S12', 40, 'acc_random_em') * 100, 1)}}}")
    lines.append(f"\\newcommand{{\\MDPSlowSubOneTwenty}}{{{vn_num(mdp_val('slow_mixing_K4_S15', 120, 'acc_subspace') * 100, 1)}}}")
    lines.append(f"\\newcommand{{\\MDPSlowNoProjOneTwenty}}{{{vn_num(mdp_val('slow_mixing_K4_S15', 120, 'acc_noproj') * 100, 1)}}}")
    lines.append(f"\\newcommand{{\\MDPSlowSubEMOneTwenty}}{{{vn_num(mdp_val('slow_mixing_K4_S15', 120, 'acc_subspace_em') * 100, 1)}}}")
    lines.append(f"\\newcommand{{\\MDPSlowRandEMOneTwenty}}{{{vn_num(mdp_val('slow_mixing_K4_S15', 120, 'acc_random_em') * 100, 1)}}}")

    # Proposed Online Fair-EvePPR 10-seed macros
    def ci_val(r, d, col):
        return float(ci_df[(ci_df["regime"] == r) & (ci_df["dataset"] == d)][col].iloc[0])

    for r_code, r_name in [("Drift", "drift_3pct"), ("Stream", "streaming_1pct")]:
        for d_code, d_name in [("Books", "books"), ("Blogs", "blogs"), ("Mind", "mind")]:
            p = f"Prop{r_code}{d_code}"
            lines.append(f"\\newcommand{{\\{p}Speedup}}{{{vn_num(ci_val(r_name, d_name, 'speedup_vs_scratch'), 2)}}}")
            lines.append(f"\\newcommand{{\\{p}MVRed}}{{{vn_num(ci_val(r_name, d_name, 'mv_reduction_x'), 2)}}}")
            lines.append(f"\\newcommand{{\\{p}MVSave}}{{{vn_num(ci_val(r_name, d_name, 'mv_save_pct_mean'), 1)}}}")
            lines.append(f"\\newcommand{{\\{p}MVLo}}{{{vn_num(ci_val(r_name, d_name, 'mv_save_pct_ci_lo'), 1)}}}")
            lines.append(f"\\newcommand{{\\{p}MVHi}}{{{vn_num(ci_val(r_name, d_name, 'mv_save_pct_ci_hi'), 1)}}}")
            lines.append(f"\\newcommand{{\\{p}OSPExtra}}{{{vn_num(ci_val(r_name, d_name, 'osp_extra_mv_save_pct_mean'), 1)}}}")
            lines.append(f"\\newcommand{{\\{p}GapEve}}{{{vn_num(ci_val(r_name, d_name, 'gap_eve_mean'), 3)}}}")
            lines.append(f"\\newcommand{{\\{p}GapOn}}{{{vn_num(ci_val(r_name, d_name, 'gap_on_mean'), 4)}}}")

    for d_code, d_name in [("Books", "books"), ("Blogs", "blogs"), ("Mind", "mind")]:
        row = ht_ci[ht_ci["dataset"] == d_name].iloc[0]
        p = f"PropHT{d_code}"
        lines.append(f"\\newcommand{{\\{p}Raw}}{{{vn_num(float(row['ht_raw_mean']), 2)}}}")
        lines.append(f"\\newcommand{{\\{p}On}}{{{vn_num(float(row['ht_on_mean']), 2)}}}")
        lines.append(f"\\newcommand{{\\{p}Red}}{{{vn_num(float(row['ht_red_pct_mean']), 1)}}}")
        lines.append(f"\\newcommand{{\\{p}Lo}}{{{vn_num(float(row['ht_red_pct_ci_lo']), 1)}}}")
        lines.append(f"\\newcommand{{\\{p}Hi}}{{{vn_num(float(row['ht_red_pct_ci_hi']), 1)}}}")
        lines.append(f"\\newcommand{{\\{p}LamRaw}}{{{vn_num(float(row['lambda2_raw_mean']), 3)}}}")
        lines.append(f"\\newcommand{{\\{p}LamOn}}{{{vn_num(float(row['lambda2_on_mean']), 3)}}}")

    # Table row macros for Chapter 4
    ht_rows = []
    for g in ["karate-club", "football", "facebook-small", "communities-500", "facebook"]:
        ex_ht = vn_num(ht_val(g, "exact-sparse", "mean_exact_ht"), 1)
        m_loc = vn_num(ht_val(g, "local-delete", "mean_rel_error") * 100, 2)
        m_cut = vn_num(ht_val(g, "cutoff", "mean_rel_error") * 100, 2)
        m_smp = vn_num(ht_val(g, "sampling", "mean_rel_error") * 100, 2)
        s_loc = vn_int(ht_val(g, "local-delete", "mean_samples"))
        s_smp = vn_int(ht_val(g, "sampling", "mean_samples"))
        ht_rows.append(f"{g} & {ex_ht} & \\textbf{{{m_loc}\\%}} & {m_cut}\\% & {m_smp}\\% & \\textbf{{{s_loc}}} & {s_smp}\\\\")
    lines.append("\\newcommand{\\HTTableRows}{%\n" + "\n".join(ht_rows) + "\n}")

    fp_rows = []
    for d, d_label in [("books", "books"), ("blogs", "blogs"), ("mind", "mind"), ("soc-political-retweet", "retweet")]:
        for m, m_label in [("FairGD_C", "FairGD $C(P)$"), ("FairGD_Cprime", "FairGD $C'(P)$"), ("GroupAdaptGD_C", "GroupAdaptGD $C(P)$")]:
            r = fp_tab[(fp_tab["dataset"] == d) & (fp_tab["method"] == m)].iloc[0]
            fp_rows.append(
                f"{d_label} & {m_label} & {int(r['iters'])} & ${vn_sci(r['init_loss'], 2)}$ & ${vn_sci(r['final_loss'], 2)}$ "
                f"& {vn_num(r['weight_shift_frob'] * 100, 2)}\\% & {vn_num(r['spearman_pr'], 3)} & {vn_num(r['lambda2_new'], 3)}\\\\"
            )
    lines.append("\\newcommand{\\FPTableRows}{%\n" + "\n".join(fp_rows) + "\n}")

    ci_rows_tex = []
    for r_name, r_label in [("drift_3pct", "Drift 3\\%"), ("streaming_1pct", "Streaming 1\\%")]:
        for d in ["books", "blogs", "mind"]:
            r = ci_df[(ci_df["regime"] == r_name) & (ci_df["dataset"] == d)].iloc[0]
            ci_rows_tex.append(
                f"{r_label} & {d} & {vn_num(r['gap_eve_mean'], 3)} & \\textbf{{{vn_num(r['gap_on_mean'], 4)}}} "
                f"& {vn_num(r['mv_scr_mean'], 0)} & {vn_num(r['mv_ws_mean'], 0)} & \\textbf{{{vn_num(r['mv_on_mean'], 0)}}} "
                f"& \\textbf{{{vn_num(r['speedup_vs_scratch'], 2)}$\\times$}} & +{vn_num(r['osp_extra_mv_save_pct_mean'], 1)}\\%\\\\"
            )
    lines.append("\\newcommand{\\PropMultiseedRows}{%\n" + "\n".join(ci_rows_tex) + "\n}")

    ht_ci_rows_tex = []
    for d in ["books", "blogs", "mind"]:
        r = ht_ci[ht_ci["dataset"] == d].iloc[0]
        ht_ci_rows_tex.append(
            f"{d} & {vn_num(r['ht_raw_mean'], 2)} & \\textbf{{{vn_num(r['ht_on_mean'], 2)}}} "
            f"& \\textbf{{$-${vn_num(r['ht_red_pct_mean'], 1)}\\%}} [{vn_num(r['ht_red_pct_ci_lo'], 1)}; {vn_num(r['ht_red_pct_ci_hi'], 1)}] "
            f"& {vn_num(r['lambda2_raw_mean'], 3)} & {vn_num(r['lambda2_on_mean'], 3)}\\\\"
        )
    lines.append("\\newcommand{\\PropHittingRows}{%\n" + "\n".join(ht_ci_rows_tex) + "\n}")

    # Box-constrained ablation rows from single-seed summary_table.csv
    box_rows_tex = []
    for r_name, r_label in [("drift_3pct", "Drift 3\\%"), ("streaming_1pct", "Streaming 1\\%")]:
        for d in ["books", "blogs", "mind"]:
            r_on = prop_1s[(prop_1s["regime"] == r_name) & (prop_1s["dataset"] == d) & (prop_1s["method"] == "Online-Fair-EvePPR")].iloc[0]
            r_bx = prop_1s[(prop_1s["regime"] == r_name) & (prop_1s["dataset"] == d) & (prop_1s["method"] == "Online-Fair-EvePPR-Box")].iloc[0]
            box_rows_tex.append(
                f"{r_label} & {d} & {vn_num(r_on['mean_gap'], 4)} & {vn_num(r_on['mean_time_ms'], 2)} ms "
                f"& {vn_num(r_bx['mean_gap'], 4)} & {vn_num(r_bx['mean_time_ms'], 2)} ms & {vn_num(r_bx['speedup_vs_scratch'], 2)}$\\times$\\\\"
            )
    lines.append("\\newcommand{\\PropBoxRows}{%\n" + "\n".join(box_rows_tex) + "\n}")

    (DATA_DIR / "results_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Generated all 7 vector PDF figures and results_macros.tex successfully!")


if __name__ == "__main__":
    build_figures()
    build_latex_macros()
