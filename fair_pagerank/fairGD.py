import time

import networkx as nx
import scipy.sparse as sparse
from collections import defaultdict
import numpy as np
from scipy.sparse import csr_matrix, identity
import gc





from numba import njit

@njit
def projection_simplex_numba(v, z=1.0):
    '''
    implementation of Duchi et al's projection to simplex, i.e., C_1(P) in the paper
    :param v: array before projection
    :param z: 1 in this case
    :return: array after projection
    '''
    n = v.size
    # 1) sort descending
    u = np.empty(n, v.dtype)
    idx = np.argsort(v)        # returns ascending indices
    for i in range(n):
        u[i] = v[idx[n-1-i]]
    # 2) cumulative sum minus z
    cssv = np.empty(n, v.dtype)
    total = 0.0
    for i in range(n):
        total += u[i]
        cssv[i] = total - z
    # 3) find rho = max { i | u[i] - cssv[i]/(i+1) > 0 }
    rho = -1
    for i in range(n):
        if u[i] - cssv[i]/(i+1) > 0:
            rho = i
    # 4) compute theta and project
    theta = cssv[rho] / (rho + 1)
    w = np.empty(n, v.dtype)
    for i in range(n):
        w[i] = v[i] - theta
        if w[i] < 0:
            w[i] = 0.0
    return w



def rowNormalize(A: sparse.csr_array) -> sparse.csr_array:
    S = A.sum(axis=1)
    S[S != 0] = 1.0 / S[S != 0]
    Q = sparse.spdiags(S, 0, A.shape)
    return sparse.csr_array(Q @ A)


@njit
def projection_simplex_plus_box_numba(r, a, b):
    '''
    implementation of projection for constraint C_1(P) \cap C_2(P)
    :param r: orignal array before projection (s in the paper)
    :param a: lower bound array (l in the paper)
    :param b: upper bound array (u in the paper)
    :return: array after projection (s* in the paper)
    '''
    n = r.size
    # trivial 1‐D case
    if n == 1:
        out1 = np.empty(1, r.dtype)
        out1[0] = 1.0
        return out1

    # 1) build the 2n breakpoints λ = [a−r, b−r]
    lam2 = np.empty(2*n, r.dtype)
    for i in range(n):
        lam2[i]     = a[i] - r[i]
        lam2[n + i] = b[i] - r[i]

    # 2) sort them
    idx = np.argsort(lam2)   # indices into lam2
    lam = np.empty_like(lam2)
    for i in range(2*n):
        lam[i] = lam2[idx[i]]

    # 3) build slope counts “active” of length 2n−1
    active = np.empty(2*n - 1, np.int64)
    acc = 0
    for i in range(2*n - 1):
        # if this breakpoint came from a[i] (idx<i<n) slope +1, else −1
        if idx[i] < n:
            acc += 1
        else:
            acc -= 1
        active[i] = acc

    # 4) cumulative total = sum(a) + ∑ active[j] * (lam[j+1]−lam[j])
    totals = np.empty(2*n - 1, r.dtype)
    sum_a = 0.0
    for i in range(n):
        sum_a += a[i]
    acc2 = sum_a
    for j in range(2*n - 1):
        acc2 += active[j] * (lam[j+1] - lam[j])
        totals[j] = acc2

    # 5) find the first j where totals[j] ≥ 1
    j = 0
    while j < totals.shape[0] and totals[j] < 1.0:
        j += 1

    # 6) compute λ = (1 − totals[j]) / active[j] + lam[j+1]
    lam_star = (1.0 - totals[j]) / active[j] + lam[j+1]

    # 7) final projection
    out = np.empty(n, r.dtype)
    for i in range(n):
        t = r[i] + lam_star
        # clip to [a[i], b[i]]
        if t < a[i]:
            out[i] = a[i]
        elif t > b[i]:
            out[i] = b[i]
        else:
            out[i] = t
    return out


class FairGD:

    def __init__(self, G: nx.Graph, attr_name='label') -> None:

        selfG = nx.DiGraph(G)
        self.N = len(selfG.nodes)
        self.P = rowNormalize(
            nx.to_scipy_sparse_array(selfG, dtype=np.float64))

        self.attr_name = attr_name

        original_labels = np.array([selfG.nodes[node][self.attr_name] for node in selfG.nodes])
        unique_labels = np.unique(original_labels)

        # note: self.label_mapping is called in other baseline algorithms to ensure group indicator consistency
        self.label_mapping = {label: idx for idx, label in enumerate(unique_labels)}
        self.labels = np.array([self.label_mapping[selfG.nodes[node][self.attr_name]]
                                for node in selfG.nodes])
        self.labels_cnt = defaultdict(int)
        for label in self.labels:
            self.labels_cnt[label] += 1
        self.n_labels = len(self.labels_cnt)  # number of labels

    def run_fpr(self, targets=None, gamma=0.15, lr=0.1,
                max_iter = 80, eps=1.0e-8, tol=1.0e-6, max_change=1.0e3, delta=None, epsilon = None, verbose=True):

        '''
        This is the FairGD algorithm for non-restricted case / restricted phi-pagerank problem

        '''

        S = self.P.sum(axis=1)
        self.is_sink = np.where(S == 0, 1, 0)  # indicator of sink nodes, vector
        self.gamma = gamma
        n_losses = self.n_labels   # number of groups
        restart_vec = np.ones((self.N), dtype=np.float64) / self.N

        group_indicator_matrix = np.zeros((self.n_labels, self.N), dtype=np.float64)  # group indicator, row i is multi-hot vector represennting group i
        phi = np.zeros(n_losses, dtype=np.float64)  # target pagerank vector, 1d vector.

        for group_idx in range(n_losses):
            group_indicator_matrix[group_idx] = np.where(self.labels == group_idx, 1, 0)
            phi[group_idx] = targets[group_idx] if targets is not None else self.labels_cnt[group_idx] / self.N

        # initialize group-pr-score, loss, w_diff, pre allocate space. # they are  pagerank of target groups/loss/weight change
        group_pr_score_iter_group, loss,w_diff  = 0, np.zeros(max_iter ), np.zeros(max_iter  )
        lr = lr * 2 * (1 - gamma) / n_losses  # line 11 parameter

        initP, initP_data = self.P, self.P.data # data, indices and indptr structure / # ndarray of size (len(nonempty data),)

        nonzeros = initP.nonzero()  # tuples, (row_idx_array, column_idx_array) such that initP[row, column] != 0
        cur_diff, init_norm = 0.0, np.sum(initP_data ** 2) ** 0.5
        stop_cnt_increase, stop_cnt_converge = 0,0

        for _ in range(max_iter):

            pr_vector = self.pagerank(personalization=restart_vec)

            # OnekU, in the paper is the variable y_k = 1_k^T U^{-1}
            OnekU = self.getPersonalizedGroupPagerank(
                        group_indicator_matrix, restart_vec, gamma=gamma, K=30)

            group_pr_score_iter_group= np.sum(pr_vector * group_indicator_matrix, axis=1)  # current group page rank scores
            loss[_] = np.sum((group_pr_score_iter_group- phi) ** 2) / n_losses  # losses as defined in the paper
            w_diff[_] = cur_diff


            if loss[_] < tol:  # achieve almost optimal
                print('loss almost zero')
                break
            elif _ > 0 and abs(loss[_] - loss[_ - 1]) < eps:  # loss has converged
                stop_cnt_converge += 1
                if stop_cnt_converge == 5:
                    print('converange detected')
                    break
            elif _ > 0 and loss[_] > loss[_ - 1]:  # loss has continuously increased for over 5 times, meaning it jumped out of the local minimal and Oscillates in a bad way.
                stop_cnt_increase += 1
                if stop_cnt_increase == 15:
                    print('15 consecutive loss increase detected')
                    break
            else:
                stop_cnt_increase,stop_cnt_converge = 0,0

            if verbose:
                iters = 5 if self.P.shape[0]> 50000 else 50
                if _ % iters == 0 or _ == max_iter:
                    print(f"phi = {phi}, iter {_}: loss={loss[_]}")

            P_data = self.P[nonzeros] # since you only need to perform projection for non-zero elements of each row.
            diff = phi - group_pr_score_iter_group # target group-wise pagerank vector - actual group-wise pagerank vector
            grad_total = pr_vector[nonzeros[0]] * (diff @ OnekU[:, nonzeros[1]])
            P_data += lr * grad_total

            indptr = initP.indptr

            n_rows = self.P.shape[0]
            for i in range(n_rows):
                start, end = indptr[i], indptr[i + 1]  # this is the indexes for non-zero elements for i-th row in csr_array.
                if start == end:  # no non-zeros in this row
                    continue
                # dense view of the non-zero entries for row i
                nonzero_values = P_data[start:end]  # 1-D view, no copy
                # The user can copy A_view if they need to keep the original
                if not delta:
                    projected_values = projection_simplex_numba(nonzero_values)  # this gets exactly the same res
                else:
                    lows = np.maximum(0, (1 - delta) * initP_data[start:end] - epsilon)
                    ups = np.minimum(1, (1 + delta) * initP_data[start:end] + epsilon)
                    if np.any(ups < 0):
                        print('upper bound contains negative values')
                        assert False
                    projected_values = projection_simplex_plus_box_numba(nonzero_values, lows, ups)

                assert abs(np.sum(projected_values) - 1)<1e-5

                if len(projected_values) != (end - start):
                    raise ValueError("map_fn must return the same number of elements it received")

                P_data[start:end] = projected_values

            newP = sparse.csr_array((P_data, initP.indices, initP.indptr), shape=initP.shape)  # update the transition matrix

            cur_diff = np.sum((P_data - initP_data) ** 2) ** 0.5 / init_norm
            if cur_diff > max_change:
                print('weight change exceeds max limit, quitting training')
                break

            self.P = newP

        return  group_pr_score_iter_group, loss, w_diff


    def run_cfpr(self, targets=None, gamma=0.15, lr=0.1,
                max_iter = 80, eps=1.0e-8, tol=1.0e-6, max_change=1.0e3, delta=None, epsilon = None, verbose=True, known_best_iter = None):
        """
        This is the AdaptGD algorithm for non-restricted or restricted phi-pagerank problems.
        """

        S = self.P.sum(axis=1)
        self.is_sink = np.where(S == 0, 1, 0)  # indicator of sink nodes, vector

        self.gamma = gamma

        n_losses = self.n_labels   # number of groups

        restart_vec = np.ones((n_losses, self.N), dtype=np.float64) / self.N

        group_indicator_matrix = np.zeros((self.n_labels, self.N),
                                          dtype=np.float64)  # group indicator, row i is multi-hot vector represennting group i
        phi = np.zeros(n_losses, dtype=np.float64)  # target pagerank ratio

        for group_idx in range(self.n_labels):

            restart_vec[group_idx] = np.where(self.labels == group_idx, 1 /
                             self.labels_cnt[group_idx], 0) # group adapated restart vectors. row i is restart vector that starts from group i only.
            group_indicator_matrix[group_idx] = np.where(self.labels == group_idx, 1, 0)
            phi[group_idx] = targets[group_idx] if targets is not None else self.labels_cnt[group_idx] / self.N


        # initialize group-pr-score, loss, w_diff, pre allocate space. # they are  pagerank of target groups/loss/weight change
        group_pr_score_kl, loss,w_diff  = np.zeros((n_losses , n_losses)), np.zeros(max_iter ), np.zeros(max_iter  )
        lr = lr * 2 * (1 - gamma) / (n_losses**2)  # line 11 parameter

        initP, initP_data = self.P, self.P.data # data, indices and indptr structure / # ndarray of size (len(nonempty data),)
        # self.processedP = self.handel_zero_rows(initP) # replace zero rows to uniform rows.

        nonzeros = initP.nonzero()  # tuples, (row_idx_array, column_idx_array) such that initP[row, column] != 0
        # v = np.zeros((n_losses, len(nonzeros[0])))  # momentum term
        loss_k_l, cur_diff, init_norm = 0.0, 0.0, np.sum(initP_data ** 2) ** 0.5
        stop_cnt_increase,stop_cnt_converge = 0,0


        P_data = self.P[nonzeros]

        # epsilon = 1e-8  # tofix： Oh DAME, this is hard coded and did not really take the real epsilon into consideration!!!



        for _ in range(max_iter):

            P_data = self.P[nonzeros]

            loss[_] = loss_k_l / (n_losses ** 2)  # losses as defined in the paper
            w_diff[_] = cur_diff

            pr_vectors = np.zeros((self.n_labels, self.N), dtype=np.float64)  # p_l for all l in [n_losses]

            for k in range(n_losses):
                OnekU = self.getPersonalizedGroupPagerank(
                            group_indicator_matrix, restart_vec[k], gamma=gamma, K=30)  # 1_k^T U^{-T}, needed to calculate the gradients

            loss_k_l = 0
            ## original gradient descent
            for l in range(n_losses):
                # calculate p_l for each l
                pr_vectors[l] = self.pagerank(personalization=restart_vec[l])

                for k in range(n_losses):
                    # todo: if reshape group_pr_score_iter_group and phi as k^2 length vectors, this can be be done in one vectorized step.
                    # 1_k^T p_l - \phi_k
                    # group_pr_score_kl[k][l] = np.sum(pr_vectors[l] * group_indicator_matrix[k], axis=1)   # current group page rank scores
                    this_loss = np.sum(pr_vectors[l] * group_indicator_matrix[k]) - phi[k]  # current group page rank scores
                    loss_k_l += this_loss ** 2

                    # p_l (1_k^T U^-1)
                    grad = pr_vectors[l][nonzeros[0]] * OnekU[k][nonzeros[1]] * this_loss

                    P_data -= lr * grad  # note: I have tried Adam optimizer, it does not give better solution.


            if _>0 and loss[_] < tol:  # achieve almost optimal
                print('loss almost zero')
                break
            elif _ > 0 and abs(loss[_] - loss[_ - 1]) < eps:  # loss has converged
                stop_cnt_converge += 1
                if stop_cnt_converge == 15:
                    print('converange detected')
                    break

            elif _ > 0 and loss[_] > loss[
                _ - 1]:  # loss has continuously increased for over 5 times, meaning it jumped out of the local minimal and Oscillates in a bad way.
                stop_cnt_increase += 1
                if stop_cnt_increase == 15:
                    print('30 consecutive loss increase detected')
                    break
            else:
                stop_cnt_increase, stop_cnt_converge = 0, 0

            if verbose:
                iters = 5 if self.P.shape[0] > 50000 else 50
                if _ % iters == 0 or _ == max_iter:
                    print(f"phi = {phi}, iter {_}: loss={loss[_]}")


            indptr = initP.indptr   # tracking starting and ending index of non-zero elements in each row.

            n_rows = self.P.shape[0]
            for i in range(n_rows):
                start, end = indptr[i], indptr[i + 1]
                if start == end:  # no non-zeros in this row
                    continue
                # dense view of the non-zero entries for row i
                nonzero_values = P_data[start:end]  # 1-D view, no copy
                # The user can copy A_view if they need to keep the original
                if not delta:  # non-restricted case
                    projected_values = projection_simplex_numba(nonzero_values)  # map_fn may mutate or copy
                else:  # restricted case
                    lows = np.maximum(0,(1 - delta) * initP_data[start:end] - epsilon)
                    ups = np.minimum(1, (1 + delta) * initP_data[start:end] + epsilon)
                    projected_values = projection_simplex_plus_box_numba(nonzero_values, lows, ups)

                P_data[start:end] = projected_values

            newP = sparse.csr_array((P_data, initP.indices, initP.indptr), shape=initP.shape)

            cur_diff = np.sum((newP.data - initP_data) ** 2) ** 0.5 / init_norm
            if cur_diff > max_change:
                print('weight change exceeds max limit, quitting training')
                break

            self.P = newP

        return  group_pr_score_kl, loss, w_diff




    def getGroupPagerank(self, rs, personalization=None):
        """
        Return the pagerank of the target group indicated by rs.
        rs: array-like of shape (N,) or (M, N). The indicator vector of target group.
        """
        pr = self.pagerank(personalization=personalization)
        # pr = self.pagerank_vec
        return np.sum(pr * rs, axis=1)

    def getPersonalizedGroupPagerank(self, rs, v, gamma=0.15, K=20):
        """
        Calculate Q e_R.
        rs: array-like of shape (N,) or (M, N). The indicator vector of target group.
        v: array-like of shape (N,). The jump vector.
        """
        P_T = self.P.T
        r_Q = np.array(rs, dtype=np.float64)
        r_P = np.array(rs, dtype=np.float64)
        for i in range(1, K + 1):
            r_P = (1 - gamma) * (r_P @ P_T + np.outer(r_P @ v, self.is_sink))
            r_Q += r_P

        return r_Q


    # pagerank that takes a sparse.csr array self.P for iteration and output an array
    def pagerank(self, gamma=0.15, personalization=None, max_iter=60, tol=1.0e-5, nstart=None, weight='weight',
                 sinking=None):

        alpha = 1 - gamma
        N = self.P.shape[0]
        row_sum = self.P.sum(axis=1)  # this is a np array
        row_sum[row_sum != 0] = 1.0 / row_sum[row_sum != 0]

        degree_matrix = sparse.csr_array(sparse.spdiags(row_sum.T, 0, self.P.shape))
        P = degree_matrix @ self.P  # A@B 用法同A.dot(B) if A is (m, n), B must be (n, p))

        # initial vector
        if nstart is None:
            x = np.repeat(1.0 / N, N)
        else:
            x = np.array(nstart)
            x /= x.sum()

        # Personalization vector. small p is researt vector
        if personalization is None:
            restart_vec = np.repeat(1.0 / N, N)
        else:
            restart_vec = np.array(personalization, dtype=np.float32)
            if restart_vec.sum() == 0:
                raise ZeroDivisionError
            restart_vec /= restart_vec.sum()

        # sinking nodes  # todo: note that this should be calculated each time because non-sinking nodes could become sinking nodes during edge reweighting
        if sinking is None:
            sinking_weights = restart_vec
        else:
            # Convert the sinking dictionary into an array in nodelist order
            sinking_weights = np.array(sinking)  # 1*num_nodes
            sinking_weights /= sinking_weights.sum()
        is_sinking = np.where(row_sum == 0)[0]

        # power iteration: make up to max_iter iterations, x is pagerank vector. this is exactly as in paper, equation (1).
        # note that all zero rows are already handeled here. needs some understanding.
        # note: do not need to replace all zero rows with uniform rows, here it takes original transition matrix as input and get the correct pagerank score.
        for _ in range(max_iter):
            xlast = x

            # gamma v^T + (1 - gamma) p^T P + (1 - gamma) p^T P_prime. P_prime is matrix with sinking node places having uniform vectors
            x = alpha * (x @ P + sum(x[is_sinking]) * sinking_weights) + gamma * restart_vec
            # check convergence, l1 norm
            err = np.absolute(x - xlast).sum()
            if err < N * tol:
                return x
        raise nx.PowerIterationFailedConvergence(max_iter)





def group_pagerank(G, P, personalization=None):
    """
    Return the pagerank scores of each group.
    G: networkx graph
    P: transition matrix
    personalization: the jump vector. If None, using the uniform distribution.
    """
    G_ = nx.DiGraph(G)
    nodelist = list(G_.nodes)
    for i, j in zip(*P.nonzero()):
        G_.edges[nodelist[i], nodelist[j]]["weight"] = P[i, j]
    fgd = FairGD(G_)
    pr = fgd.pagerank(personalization=personalization)
    group_pr = defaultdict(int)
    for i in range(len(pr)):
        group_pr[fgd.labels[i]] += pr[i]
    return group_pr


def fair_loss(G, P, target, personalization=None):
    group_pr = group_pagerank(G, P, personalization=personalization)
    return sum((group_pr[label] - target[label]) ** 2 for label in target) / len(target)

