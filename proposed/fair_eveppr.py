"""Online Fair-EvePPR: Fairness-aware PageRank on Evolving Markov Graphs.

Unifies:
  - WSDM 2026 (Wang et al.): Fairness-aware PageRank via projected gradient edge reweighting
    under both C(P) (simplex) and C'(P) (box + simplex) constraints.
  - WWW 2023 (Li, Fu & He): Offset Propagation (OSP) for incremental PageRank updates.
  - NeurIPS 2025 (Haris et al.) & Week 3/6 theory: Cross-group hitting times & spectral gap |lambda_2|.

Key algorithmic contribution:
  1. Warm-start inheritance of fair transition weights P_hat_{t-1} onto surviving edges of G_t.
  2. Primal Offset Propagation (OSP) for the stationary distribution pi_t.
  3. Dual / Adjoint Offset Propagation for the gradient sensitivity matrix
     Y_k = 1_k^T (I - (1-gamma) P_eff^T)^{-1}, accelerating every GD iteration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numba import njit


@njit
def project_simplex_1d(v: np.ndarray, z: float = 1.0) -> np.ndarray:
    """Euclidean projection onto the probability simplex {w >= 0, sum(w) = z} (Duchi et al.)."""
    n = v.size
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    rho = 0
    for i in range(n):
        if u[i] - cssv[i] / (i + 1) > 0.0:
            rho = i
    theta = cssv[rho] / (rho + 1)
    w = np.empty(n, dtype=np.float64)
    for i in range(n):
        val = v[i] - theta
        w[i] = val if val > 0.0 else 0.0
    return w


@njit
def project_simplex_box_1d(r: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection onto {w : a <= w <= b, sum(w) = 1} (C'(P) constraint)."""
    n = r.size
    if n == 1:
        out1 = np.empty(1, dtype=np.float64)
        out1[0] = 1.0
        return out1

    lam2 = np.empty(2 * n, dtype=np.float64)
    for i in range(n):
        lam2[i] = a[i] - r[i]
        lam2[n + i] = b[i] - r[i]

    idx = np.argsort(lam2)
    lam = np.empty(2 * n, dtype=np.float64)
    for i in range(2 * n):
        lam[i] = lam2[idx[i]]

    active = np.empty(2 * n - 1, dtype=np.int64)
    acc = 0
    for i in range(2 * n - 1):
        if idx[i] < n:
            acc += 1
        else:
            acc -= 1
        active[i] = acc

    sum_a = 0.0
    for i in range(n):
        sum_a += a[i]

    totals = np.empty(2 * n - 1, dtype=np.float64)
    acc2 = sum_a
    for j in range(2 * n - 1):
        acc2 += active[j] * (lam[j + 1] - lam[j])
        totals[j] = acc2

    j = 0
    while j < 2 * n - 2 and totals[j] < 1.0:
        j += 1

    if active[j] != 0:
        lam_star = (1.0 - totals[j]) / active[j] + lam[j + 1]
    else:
        lam_star = lam[j]

    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        t = r[i] + lam_star
        if t < a[i]:
            out[i] = a[i]
        elif t > b[i]:
            out[i] = b[i]
        else:
            out[i] = t
    return out


@njit
def project_rows_simplex(data: np.ndarray, indptr: np.ndarray) -> np.ndarray:
    """Project every non-empty CSR row onto the probability simplex C(P)."""
    out = np.empty_like(data)
    n_rows = indptr.size - 1
    for i in range(n_rows):
        start, end = indptr[i], indptr[i + 1]
        if start == end:
            continue
        out[start:end] = project_simplex_1d(data[start:end], 1.0)
    return out


@njit
def project_rows_simplex_box(
    data: np.ndarray, init_data: np.ndarray, indptr: np.ndarray, delta: float, epsilon: float
) -> np.ndarray:
    """Project every non-empty CSR row onto the box-constrained simplex C'(P)."""
    out = np.empty_like(data)
    n_rows = indptr.size - 1
    for i in range(n_rows):
        start, end = indptr[i], indptr[i + 1]
        if start == end:
            continue
        k = end - start
        lows = np.empty(k, dtype=np.float64)
        ups = np.empty(k, dtype=np.float64)
        for m in range(k):
            base = init_data[start + m]
            lo = (1.0 - delta) * base - epsilon
            hi = (1.0 + delta) * base + epsilon
            lows[m] = lo if lo > 0.0 else 0.0
            ups[m] = hi if hi < 1.0 else 1.0
        out[start:end] = project_simplex_box_1d(data[start:end], lows, ups)
    return out


def row_normalize(A: sp.csr_matrix) -> sp.csr_matrix:
    """Row-normalize a non-negative CSR matrix (leaving zero rows as sink rows)."""
    A = A.tocsr().astype(np.float64, copy=True)
    row_sums = np.asarray(A.sum(axis=1)).ravel()
    inv = np.divide(1.0, row_sums, out=np.zeros_like(row_sums), where=row_sums > 0.0)
    return (sp.diags(inv) @ A).tocsr()


def _sink_mask(P: sp.csr_matrix) -> np.ndarray:
    return np.diff(P.indptr) == 0


def pagerank_power_iteration(
    P: sp.csr_matrix,
    gamma: float = 0.15,
    restart_vec: Optional[np.ndarray] = None,
    x0: Optional[np.ndarray] = None,
    max_iter: int = 200,
    tol: float = 1e-9,
    is_sink: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, int]:
    """Exact PageRank stationary distribution pi = (1-gamma)(pi P + sink_mass * v) + gamma * v."""
    N = P.shape[0]
    v = np.full(N, 1.0 / N, dtype=np.float64) if restart_vec is None else restart_vec
    x = v.copy() if x0 is None else x0.astype(np.float64, copy=True)
    sink = _sink_mask(P) if is_sink is None else is_sink
    has_sink = bool(sink.any())
    alpha = 1.0 - gamma

    for it in range(1, max_iter + 1):
        sink_mass = float(x[sink].sum()) if has_sink else 0.0
        x_new = alpha * (x @ P + sink_mass * v) + gamma * v
        if float(np.abs(x_new - x).sum()) < tol:
            return x_new, it
        x = x_new
    return x, max_iter


def pagerank_osp(
    pi_prev: np.ndarray,
    P_prev: sp.csr_matrix,
    P_new: sp.csr_matrix,
    gamma: float = 0.15,
    restart_vec: Optional[np.ndarray] = None,
    eps: float = 1e-8,
    max_iter: int = 100,
    is_sink: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, int]:
    """Primal Offset Propagation (EvePPR-style) for row-stochastic PageRank with sink handling."""
    N = P_new.shape[0]
    v = np.full(N, 1.0 / N, dtype=np.float64) if restart_vec is None else restart_vec
    alpha = 1.0 - gamma
    sink_new = _sink_mask(P_new) if is_sink is None else is_sink
    has_sink = bool(sink_new.any())

    sink_mass_0 = float(pi_prev[sink_new].sum()) if has_sink else 0.0
    rhs = alpha * (pi_prev @ P_new + sink_mass_0 * v) + gamma * v
    q = rhs - pi_prev

    if float(np.abs(q).sum()) <= eps:
        pi_acc = pi_prev + q
        return pi_acc / float(pi_acc.sum()), 1

    pi_acc = pi_prev + q
    r = q
    steps = 1
    for _ in range(1, max_iter):
        sink_r = float(r[sink_new].sum()) if has_sink else 0.0
        r = alpha * (r @ P_new + sink_r * v)
        pi_acc = pi_acc + r
        steps += 1
        if float(np.abs(r).sum()) <= eps:
            break
    s = float(pi_acc.sum())
    if s > 0.0:
        pi_acc /= s
    return pi_acc, steps


def adjoint_power_series(
    P: sp.csr_matrix,
    group_ind: np.ndarray,
    restart_vec: np.ndarray,
    gamma: float = 0.15,
    max_iter: int = 35,
    tol: float = 1e-7,
    is_sink_f: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, int]:
    """Compute Y = G (I - (1-gamma) P_eff^T)^{-1} via cold-start Neumann series."""
    alpha = 1.0 - gamma
    sink_f = _sink_mask(P).astype(np.float64) if is_sink_f is None else is_sink_f
    has_sink = bool(sink_f.any())
    # Note: (term @ P.T) == (P @ term.T).T, avoiding explicit CSR transpose!
    Y = group_ind.astype(np.float64, copy=True)
    term = group_ind.astype(np.float64, copy=True)
    steps = 0
    for it in range(1, max_iter + 1):
        prod = (P @ term.T).T
        if has_sink:
            prod = prod + np.outer(term @ restart_vec, sink_f)
        term = alpha * prod
        Y += term
        steps = it
        if float(np.max(np.abs(term))) < tol:
            break
    return Y, steps


def adjoint_osp(
    Y_prev: np.ndarray,
    P_new: sp.csr_matrix,
    group_ind: np.ndarray,
    restart_vec: np.ndarray,
    gamma: float = 0.15,
    eps: float = 1e-6,
    max_iter: int = 35,
    is_sink_f: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, int]:
    """Dual / Adjoint Offset Propagation for Y = G + (1-gamma) Y P_eff^T."""
    alpha = 1.0 - gamma
    sink_f = _sink_mask(P_new).astype(np.float64) if is_sink_f is None else is_sink_f
    has_sink = bool(sink_f.any())

    prod0 = (P_new @ Y_prev.T).T
    if has_sink:
        prod0 = prod0 + np.outer(Y_prev @ restart_vec, sink_f)
    R = group_ind + alpha * prod0 - Y_prev
    Y_acc = Y_prev + R
    steps = 1
    if float(np.max(np.abs(R))) <= eps:
        return Y_acc, steps

    for _ in range(1, max_iter):
        prod = (P_new @ R.T).T
        if has_sink:
            prod = prod + np.outer(R @ restart_vec, sink_f)
        R = alpha * prod
        Y_acc += R
        steps += 1
        if float(np.max(np.abs(R))) <= eps:
            break
    return Y_acc, steps


def warm_start_transition(P_prev_fair: sp.csr_matrix, P_raw_new: sp.csr_matrix) -> sp.csr_matrix:
    """Inherit fair transition weights from P_prev_fair onto surviving edges of P_raw_new."""
    P_raw = P_raw_new.tocsr()
    P_prev = P_prev_fair.tocsr()
    rows, cols = P_raw.nonzero()
    prev_vals = np.asarray(P_prev[rows, cols]).ravel()
    raw_vals = P_raw.data.copy()
    prev_mask = prev_vals > 0.0
    blended = np.where(prev_mask, prev_vals, raw_vals)
    P_warm = sp.csr_matrix((blended, P_raw.indices.copy(), P_raw.indptr.copy()), shape=P_raw.shape)
    return row_normalize(P_warm)


def stationary_residual(P: sp.csr_matrix, pi: np.ndarray, gamma: float = 0.15) -> float:
    N = P.shape[0]
    v = np.full(N, 1.0 / N, dtype=np.float64)
    is_sink = _sink_mask(P)
    sink_mass = float(pi[is_sink].sum()) if is_sink.any() else 0.0
    pi_next = (1.0 - gamma) * (pi @ P + sink_mass * v) + gamma * v
    return float(np.abs(pi_next - pi).sum())


def google_lambda2_abs(P: sp.csr_matrix, gamma: float = 0.15) -> float:
    """Compute |lambda_2| of the Google matrix G = (1-gamma) P_eff + gamma 1 v^T."""
    N = P.shape[0]
    is_sink = _sink_mask(P)
    v = np.full(N, 1.0 / N, dtype=np.float64)
    P_T = P.T.tocsr()

    def matvec(x: np.ndarray) -> np.ndarray:
        sink_m = float(x[is_sink].sum()) if is_sink.any() else 0.0
        return (1.0 - gamma) * (P_T @ x + sink_m * v) + gamma * float(x.sum()) * v

    op = spla.LinearOperator((N, N), matvec=matvec, dtype=np.float64)
    try:
        vals = spla.eigs(op, k=2, which="LM", tol=1e-5, maxiter=1500, return_eigenvectors=False)
        mods = np.sort(np.abs(vals))[::-1]
        return float(mods[1]) if len(mods) > 1 else 0.0
    except Exception:
        return float("nan")


def cross_group_hitting_time(
    P: sp.csr_matrix, labels: np.ndarray, src_group: int, dst_group: int, gamma: float = 0.15
) -> float:
    """Exact expected hitting time h(src_group -> dst_group) under the Google Markov chain (Week 3)."""
    N = P.shape[0]
    dst_mask = labels == dst_group
    src_mask = labels == src_group
    keep = np.where(~dst_mask)[0]
    n_k = len(keep)
    if n_k == 0 or not src_mask.any():
        return 0.0

    alpha = 1.0 - gamma
    is_sink = _sink_mask(P)
    P_kk = P[keep][:, keep].tocsr()
    c_k = np.where(is_sink[keep], 1.0, gamma)
    v_k = np.full(n_k, 1.0 / N, dtype=np.float64)

    A = sp.eye(n_k, format="csc") - alpha * P_kk.tocsc()
    lu = spla.splu(A)
    z1 = lu.solve(np.ones(n_k, dtype=np.float64))
    z2 = lu.solve(c_k)
    denom = 1.0 - float(v_k @ z2)
    t_k = z1 + (float(v_k @ z1) / denom) * z2

    keep_pos = {int(node): idx for idx, node in enumerate(keep)}
    src_indices = [keep_pos[int(u)] for u in np.where(src_mask)[0] if int(u) in keep_pos]
    return float(np.mean(t_k[src_indices])) if src_indices else 0.0


@dataclass
class StepResult:
    P_hat: sp.csr_matrix
    pi: np.ndarray
    Y_adj: Optional[np.ndarray]
    iters: int
    primal_matvecs: int
    adjoint_matvecs: int
    fairness_loss: float
    max_group_gap: float


def optimize_fair_pagerank(
    P_init: sp.csr_matrix,
    labels: np.ndarray,
    target_phi: np.ndarray,
    gamma: float = 0.15,
    lr: float = 10.0,
    max_iter: int = 80,
    tol: float = 1e-6,
    use_osp: bool = False,
    pi_warm: Optional[np.ndarray] = None,
    P_prev_for_osp: Optional[sp.csr_matrix] = None,
    Y_warm: Optional[np.ndarray] = None,
    eps_osp: float = 1e-7,
    eps_adj: float = 1e-6,
    box_delta: Optional[float] = None,
    box_epsilon: Optional[float] = None,
    P_raw_ref: Optional[sp.csr_matrix] = None,
) -> StepResult:
    """Unified FairGD / WarmStart-FairGD / Online-Fair-EvePPR solver (supports C(P) and C'(P))."""
    N = P_init.shape[0]
    K = len(target_phi)
    restart_vec = np.full(N, 1.0 / N, dtype=np.float64)
    group_ind = np.zeros((K, N), dtype=np.float64)
    for k in range(K):
        group_ind[k] = (labels == k).astype(np.float64)

    step_lr = lr * 2.0 * (1.0 - gamma) / K
    P_cur = P_init.tocsr().copy()
    indptr = P_cur.indptr
    indices = P_cur.indices
    rows_nz = np.repeat(np.arange(N, dtype=np.int32), np.diff(indptr))
    cols_nz = indices
    is_sink = np.diff(indptr) == 0
    is_sink_f = is_sink.astype(np.float64)

    use_box = box_delta is not None and box_epsilon is not None
    ref_data = P_raw_ref.tocsr().data if (use_box and P_raw_ref is not None) else P_cur.data.copy()

    pi_cur = pi_warm
    P_prev = P_prev_for_osp if P_prev_for_osp is not None else P_cur
    Y_cur = Y_warm

    total_primal_mv = 0
    total_adj_mv = 0
    iters_done = 0
    best_loss = float("inf")
    best_gap = float("inf")

    for it in range(1, max_iter + 1):
        iters_done = it
        if use_osp and pi_cur is not None:
            pi_cur, mv_p = pagerank_osp(
                pi_cur, P_prev, P_cur, gamma=gamma, restart_vec=restart_vec, eps=eps_osp, is_sink=is_sink
            )
        else:
            pi_cur, mv_p = pagerank_power_iteration(
                P_cur, gamma=gamma, restart_vec=restart_vec, tol=1e-7, is_sink=is_sink
            )
        total_primal_mv += mv_p

        group_pr = group_ind @ pi_cur
        diff = target_phi - group_pr
        loss = float(np.mean(diff ** 2))
        gap = float(np.max(np.abs(diff)))
        best_loss = loss
        best_gap = gap

        if loss < tol:
            break

        if use_osp and Y_cur is not None:
            Y_cur, mv_a = adjoint_osp(
                Y_cur, P_cur, group_ind, restart_vec, gamma=gamma, eps=eps_adj, is_sink_f=is_sink_f
            )
        else:
            Y_cur, mv_a = adjoint_power_series(
                P_cur, group_ind, restart_vec, gamma=gamma, max_iter=30, is_sink_f=is_sink_f
            )
        total_adj_mv += mv_a

        grad = pi_cur[rows_nz] * (diff @ Y_cur[:, cols_nz])
        new_data = P_cur.data + step_lr * grad
        if use_box:
            proj_data = project_rows_simplex_box(new_data, ref_data, indptr, float(box_delta), float(box_epsilon))
        else:
            proj_data = project_rows_simplex(new_data, indptr)

        P_prev = P_cur
        P_cur = sp.csr_matrix((proj_data, indices, indptr), shape=P_cur.shape, copy=False)

    if use_osp and pi_cur is not None:
        pi_final, mv_p = pagerank_osp(
            pi_cur, P_prev, P_cur, gamma=gamma, restart_vec=restart_vec, eps=1e-9, is_sink=is_sink
        )
    else:
        pi_final, mv_p = pagerank_power_iteration(
            P_cur, gamma=gamma, restart_vec=restart_vec, tol=1e-9, is_sink=is_sink
        )
    total_primal_mv += mv_p
    group_pr = group_ind @ pi_final
    diff = target_phi - group_pr
    best_loss = float(np.mean(diff ** 2))
    best_gap = float(np.max(np.abs(diff)))

    return StepResult(
        P_hat=P_cur.copy(),
        pi=pi_final,
        Y_adj=Y_cur,
        iters=iters_done,
        primal_matvecs=total_primal_mv,
        adjoint_matvecs=total_adj_mv,
        fairness_loss=best_loss,
        max_group_gap=best_gap,
    )
