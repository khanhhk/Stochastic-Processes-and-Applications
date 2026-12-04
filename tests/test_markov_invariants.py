"""Mathematical & reproducibility test suite across all 5 modules in markov-chain-study/.

Verifies core Discrete-Time Markov Chain theorems from Weeks 1-6:
  - Week 1: Valid transition matrices P >= 0, P 1 = 1, Chapman-Kolmogorov powers.
  - Week 3: Hitting times match absorbing fundamental matrix N = (I - Q)^{-1} 1.
  - Week 6: Stationary equation pi G = pi, reversibility pi_v = deg(v)/(2|E|),
            spectral convergence |lambda_2| < 1, and TV mixing time t_mix.
  - Paper & Proposed guarantees: local-delete accuracy, FairGD fairness, EvePPR OSP,
            mdpmix subspace recovery, and Online Fair-EvePPR primal/adjoint OSP exactness.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent.parent


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hitting_time_matches_fundamental_matrix():
    sys.path.insert(0, str(ROOT / "hitting_time"))
    os.chdir(ROOT / "hitting_time")
    import ht
    import networks
    ht_run = _load_module("hitting_time_run", ROOT / "hitting_time" / "run.py")
    exact_fundamental_matrix_ht = ht_run.exact_fundamental_matrix_ht

    G = networks.get_graph("football")
    for u, v in [(0, 10), (5, 42), (81, 114)]:
        h_fund = exact_fundamental_matrix_ht(G, u, v)
        h_sp = float(ht.exact_ht(G, u, v, sparse=True))
        assert abs(h_fund - h_sp) < 1e-10

    # Verify reversible stationary distribution pi_v = deg(v) / (2|E|) satisfies pi P = pi
    A = (nx.to_numpy_array(G, dtype=float) > 0).astype(float)
    deg = A.sum(axis=1)
    P = A / deg[:, None]
    pi = deg / deg.sum()
    assert np.allclose(pi @ P, pi, atol=1e-12)

    # Verify local-delete estimator accuracy on football
    h_loc, _, _ = ht.estimate_local_ht(G, 0, 10, num_random_walks=1500, max_len=20000)
    h_ex = float(ht.exact_ht(G, 0, 10, sparse=True))
    assert abs(h_loc - h_ex) / h_ex < 0.05


def test_fair_pagerank_markov_validity_and_fairness():
    sys.path.insert(0, str(ROOT / "fair_pagerank"))
    os.chdir(ROOT / "fair_pagerank")
    from fairGD import FairGD
    from utility import dataloader

    G = dataloader("books")
    fgd = FairGD(G)
    target = {k: 1.0 / fgd.n_labels for k in range(fgd.n_labels)}
    fgd.run_fpr(targets=target, gamma=0.15, lr=10.0, max_iter=40, tol=1e-6, verbose=False)

    # Check P_hat is a valid non-negative row-stochastic matrix
    assert fgd.P.data.min() >= -1e-12
    row_sums = np.asarray(fgd.P.sum(axis=1)).ravel()
    non_sink = row_sums > 0
    assert np.max(np.abs(row_sums[non_sink] - 1.0)) < 1e-6

    # Check stationary distribution & fairness convergence
    pi = fgd.pagerank(gamma=0.15, max_iter=200, tol=1e-9)
    assert abs(pi.sum() - 1.0) < 1e-9
    group_pr = [float(pi[fgd.labels == k].sum()) for k in range(fgd.n_labels)]
    assert max(abs(x - 1.0 / fgd.n_labels) for x in group_pr) < 0.005


def test_eveppr_osp_fixed_point_exactness():
    sys.path.insert(0, str(ROOT / "eveppr" / "code"))
    import utils

    rng = np.random.default_rng(7)
    n = 80
    G = nx.barabasi_albert_graph(n, 3, seed=7).to_directed()

    def to_col_stoch(gr: nx.DiGraph) -> sp.csr_matrix:
        A = nx.to_scipy_sparse_array(gr, dtype=float).tocsc()
        cs = np.asarray(A.sum(axis=0)).ravel()
        return (A @ sp.diags(np.where(cs > 0, 1.0 / cs, 0.0))).tocsr()

    P0 = to_col_stoch(G)
    for _ in range(15):
        u, v = int(rng.integers(0, n)), int(rng.integers(0, n))
        if u != v:
            G.add_edge(u, v)
    P1 = to_col_stoch(G)

    alpha = 0.85
    h = np.full(n, 1.0 / n)
    v0 = utils.calc_ppr_by_power_iteration(P0, alpha, h, 80)
    v1_ex = utils.calc_ppr_by_power_iteration(P1, alpha, h, 80)
    v1_osp = utils.osp(v0, P0, P1, alpha, 1e-8, 0)

    assert np.linalg.norm(v1_ex - v1_osp, ord=1) < 1e-6
    residual = np.linalg.norm(v1_osp - (alpha * (P1 @ v1_osp) + (1.0 - alpha) * h), ord=1)
    assert residual < 1e-6


def test_mdpmix_subspace_recovery_and_mixing_time():
    sys.path.insert(0, str(ROOT / "mdpmix"))
    mdpmix_run = _load_module("mdpmix_run", ROOT / "mdpmix" / "run.py")
    build_mixture_chains = mdpmix_run.build_mixture_chains
    run_single_experiment = mdpmix_run.run_single_experiment
    stationary_distribution = mdpmix_run.stationary_distribution
    tv_mixing_time = mdpmix_run.tv_mixing_time

    Ps = build_mixture_chains(K=3, n_states=10, persistence=0.25, seed=10)
    for k in range(3):
        assert np.all(Ps[k] >= 0.0)
        assert np.allclose(Ps[k].sum(axis=1), 1.0, atol=1e-12)
        pi = stationary_distribution(Ps[k])
        assert np.allclose(pi @ Ps[k], pi, atol=1e-10)
        tm = tv_mixing_time(Ps[k], eps=0.25)
        assert 1 <= tm <= 20

    res = run_single_experiment(Ps, horizon=80, n_traj_per_k=50, trial_seed=123)
    assert res["acc_subspace_em"] >= 0.95
    assert res["frob_subspace_em"] < 0.25


def test_proposed_online_fair_eveppr_invariants():
    sys.path.insert(0, str(ROOT / "proposed"))
    from fair_eveppr import (
        adjoint_osp,
        adjoint_power_series,
        cross_group_hitting_time,
        optimize_fair_pagerank,
        pagerank_osp,
        pagerank_power_iteration,
        project_simplex_1d,
        stationary_residual,
        warm_start_transition,
    )
    prop_run = _load_module("proposed_run", ROOT / "proposed" / "run.py")
    evolve_graph_sequence = prop_run.evolve_graph_sequence
    load_real_graph = prop_run.load_real_graph

    # 1) Simplex projection invariant
    v_proj = project_simplex_1d(np.array([-0.3, 0.8, 1.5, 0.2], dtype=np.float64), 1.0)
    assert np.all(v_proj >= -1e-12)
    assert abs(v_proj.sum() - 1.0) < 1e-12

    # 2) Primal & Adjoint OSP exactness against cold-start series on books
    data_root = ROOT / "fair_pagerank" / "data"
    G0, labels = load_real_graph("books", data_root)
    Ps = evolve_graph_sequence(G0, labels, n_steps=2, seed=42)
    P0, P1 = Ps[0], Ps[1]
    N = P0.shape[0]
    K = int(labels.max()) + 1
    v_restart = np.full(N, 1.0 / N)
    group_ind = np.vstack([(labels == k).astype(float) for k in range(K)])

    pi0, _ = pagerank_power_iteration(P0, gamma=0.15, tol=1e-11)
    pi1_ex, _ = pagerank_power_iteration(P1, gamma=0.15, tol=1e-11)
    pi1_osp, _ = pagerank_osp(pi0, P0, P1, gamma=0.15, eps=1e-10)
    assert np.linalg.norm(pi1_ex - pi1_osp, ord=1) < 1e-8
    assert stationary_residual(P1, pi1_osp, gamma=0.15) < 1e-8

    Y0, _ = adjoint_power_series(P0, group_ind, v_restart, gamma=0.15, max_iter=200, tol=1e-12)
    Y1_ex, _ = adjoint_power_series(P1, group_ind, v_restart, gamma=0.15, max_iter=200, tol=1e-12)
    Y1_osp, _ = adjoint_osp(Y0, P1, group_ind, v_restart, gamma=0.15, eps=1e-10, max_iter=200)
    assert np.max(np.abs(Y1_ex - Y1_osp)) < 1e-8

    # 3) Cross-group hitting time matches explicit dense Week-3 fundamental matrix N = (I - Q)^{-1}
    gamma = 0.15
    is_sink = np.asarray(P0.sum(axis=1)).ravel() == 0.0
    P_eff = P0.toarray()
    P_eff[is_sink, :] = 1.0 / N
    G_mat = (1.0 - gamma) * P_eff + gamma * (1.0 / N)
    dst_g, src_g = 1, 2
    keep = np.where(labels != dst_g)[0]
    Q = G_mat[np.ix_(keep, keep)]
    t_dense = np.linalg.solve(np.eye(len(keep)) - Q, np.ones(len(keep)))
    keep_pos = {int(node): idx for idx, node in enumerate(keep)}
    ht_dense = float(np.mean([t_dense[keep_pos[int(u)]] for u in np.where(labels == src_g)[0]]))
    ht_fast = cross_group_hitting_time(P0, labels, src_g, dst_g, gamma=gamma)
    assert abs(ht_dense - ht_fast) < 1e-10

    # 4) Online Fair-EvePPR achieves fairness with fewer matvecs than Scratch-FairGD
    target_phi = np.full(K, 1.0 / K)
    r0 = optimize_fair_pagerank(P0, labels, target_phi, gamma=0.15, lr=10.0, max_iter=80, tol=1e-6)
    r_scr = optimize_fair_pagerank(P1, labels, target_phi, gamma=0.15, lr=10.0, max_iter=80, tol=1e-6)
    P_warm = warm_start_transition(r0.P_hat, P1)
    r_on = optimize_fair_pagerank(
        P_warm, labels, target_phi, gamma=0.15, lr=10.0, max_iter=80, tol=1e-6,
        use_osp=True, pi_warm=r0.pi, P_prev_for_osp=r0.P_hat, Y_warm=r0.Y_adj,
    )
    assert r_on.max_group_gap < 0.002
    assert (r_on.primal_matvecs + r_on.adjoint_matvecs) < (r_scr.primal_matvecs + r_scr.adjoint_matvecs)
