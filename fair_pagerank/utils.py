import networkx as nx
import numpy as np
from fairGD import FairGD
from collections import defaultdict
from scipy.sparse import csr_array,csr_matrix
from scipy import sparse




def w_diff_LFPRU_newP_optimized(G, phi, lfprp=False, attr_name="label"):

    nodelist = np.array(list(G.nodes))
    N = len(nodelist)

    fgd = FairGD(G, attr_name)
    # print(f"Memory usage after initializing FairGD: {memory_usage(-1, interval=0.1, timeout=1)[0]:.2f} MiB")

    out_number = {label: sparse.csr_array((N, 1), dtype=np.int16) for label in fgd.labels_cnt}
    nonzeros = fgd.P.nonzero()
    out_degree = np.zeros(N, dtype=np.int16)
    # print(f"Memory usage after initializing key variables: {memory_usage(-1, interval=0.1, timeout=1)[0]:.2f} MiB")

    # Calculate out_number and out_degree
    for i, j in zip(*nonzeros):
        out_number[fgd.labels[j]][i, 0] += 1
        out_degree[i] += 1
    # print(f"Memory usage after calculating out_number and out_degree: {memory_usage(-1, interval=0.1, timeout=1)[0]:.2f} MiB")

    residuals = {label: sparse.csr_array((N, 1), dtype=np.float32) for label in fgd.labels_cnt}
    kept = np.zeros(N, dtype=np.float32)
    lower_dict = np.zeros(N, dtype=np.int8)  # L_r or L_B, initialize as all zero
    # print(f"Memory usage after determining fairness conditions: {memory_usage(-1, interval=0.1, timeout=1)[0]:.2f} MiB")

    # Determine fairness condition
    for i in range(N):
        if out_degree[i] > 0:
            for label in fgd.labels_cnt:
                if out_number[label][i, 0] / out_degree[i] < phi[label]:
                    lower_dict[i] = label
        else:
            lower_dict[i] = 0  # For sinking nodes

    # Calculate kept and residuals
    for i in range(N):
        if out_degree[i] > 0:
            if lower_dict[i] == 0:
                kept[i] = phi[1] / (out_number[1][i, 0] if out_number[1][i, 0] > 0 else 1)
            else:
                kept[i] = phi[0] / (out_number[0][i, 0] if out_number[0][i, 0] > 0 else 1)
        else:
            kept[i] = 0


        res1 = phi[0] - kept[i] * out_number[0][i, 0]
        residuals[0][i, 0] = np.float32(res1)
        res2 = phi[1] - kept[i] * out_number[1][i, 0]
        residuals[1][i, 0] = np.float32(res2)



    # Initialize new_P as a CSR array
    new_P = sparse.csr_array(fgd.P.shape, dtype=np.float32)

    # Update new_P for existing edges
    for i, j in zip(*nonzeros):
        new_P[i, j] = kept[i]

    # Add the residual contributions to new_P
    for label in fgd.labels_cnt:
        # Create color_vec as a sparse row vector
        color_vec = sparse.csr_array((1, N), dtype=np.float32)
        residual_vec = residuals[label]

        for i in range(N):
            if fgd.labels[i] == label:
                color_vec[0, i] = 1 / fgd.labels_cnt[label]

        # Compute residual_matrix as the outer product of residual_vec and color_vec
        residual_matrix = residual_vec @ color_vec
        new_P += residual_matrix

        del residual_matrix


    # Compute the relative change in P
    init_norm = sparse.linalg.norm(fgd.P)
    change_norm = sparse.linalg.norm(fgd.P - new_P)



    return change_norm / init_norm, new_P


def w_diff_LFPRN_newP_optimized(G, phi, attr_name="label"):

    nodelist = np.array(list(G.nodes))
    N = len(nodelist)


    fgd = FairGD(G, attr_name)
    out_number = {label: np.zeros(N, dtype=np.int16) for label in fgd.labels_cnt}
    nonzeros = fgd.P.nonzero()

    # Calculate out_number
    for i, j in zip(*nonzeros):
        out_number[fgd.labels[j]][i] += 1

    # Initialize new_P with zeros using csr_array
    new_P = csr_array(fgd.P.shape, dtype=np.float32)

    # Construct P_label and update new_P
    for label in fgd.labels_cnt:
        # Preparing lists to efficiently build sparse matrix
        row_indices, col_indices, data_values = [], [], []

        for j in range(N):
            if fgd.labels[j] == label:
                for i in range(N):
                    if out_number[label][i] == 0:
                        # i has no outgoing edges of label type
                        row_indices.append(i)
                        col_indices.append(j)
                        data_values.append(1 / fgd.labels_cnt[label])
                    elif fgd.P[i, j] > 0:
                        # (i, j) is an edge and j is of the specified label
                        row_indices.append(i)
                        col_indices.append(j)
                        data_values.append(1 / out_number[label][i])

        if len(data_values) > 0:
            # Constructing P_label as a CSR matrix
            P_label = sparse.coo_matrix((data_values, (row_indices, col_indices)), shape=fgd.P.shape,
                                        dtype=np.float32).tocsr()

            # Adding contribution of P_label scaled by phi[label]
            new_P += P_label * phi[label]

    new_P = csr_array(new_P)
    # Compute relative change in P
    init_norm = sparse.linalg.norm(fgd.P)
    change_norm = sparse.linalg.norm(fgd.P - new_P)
    return change_norm / init_norm, new_P

def w_diff_fairwalk(G, phi, attr_name="label"):
    """
    phi: dictionary (label -> target pagerank score)
    Return:
        diff: the relative change of the matrix P after applying Fairwalk.
        new_P: the new matrix P after applying Fairwalk.
    """
    nodelist = np.array(list(G.nodes))
    N = len(nodelist)

    fgd = FairGD(G, attr_name)
    out_weights = {label: np.zeros(N) for label in fgd.labels_cnt}
    # if fgd.P is None:
    #     fgd.P = rowNormalize(
    #         nx.to_scipy_sparse_array(G, dtype=np.float64))

    nonzeros = fgd.P.nonzero()

    diff = 0
    new_P = fgd.P.copy()

    for i, j in zip(*nonzeros):
        out_weights[fgd.labels[j]][i] += fgd.P[i, j]

    sum_phi = np.zeros(N)
    for i in range(N):
        for label in fgd.labels_cnt:
            if out_weights[label][i] > 0:
                sum_phi[i] += phi[label]

    for i, j in zip(*nonzeros): # out_weights is not the number of out edges with label[j], it is sum of weights, smaller than 1.
        new_P[i, j] = (phi[fgd.labels[j]] / sum_phi[i]) / out_weights[fgd.labels[j]][i] * fgd.P[i, j]
        diff += (fgd.P[i, j] - new_P[i, j]) ** 2

    init_norm = np.sum(fgd.P ** 2) ** 0.5
    return diff ** 0.5 / init_norm, new_P

def w_diff_crosswalk(G, phi, alpha, p, attr_name="label", walk_number=20, walk_length=40, vanilla=False):
    """
    If vanilla is True, using alpha and p to reweight the edges, as in original Crosswalk.
    Otherwise, using phi to reweight the edges.
        phi: dictionary (label -> target pagerank score)
    Return:
        diff: the relative change of the matrix P after applying Crosswalk.
        new_P: the new matrix P after applying Crosswalk.
            note: checked node labeling consistency among methods.

    """
    nodelist = np.array(list(G.nodes))
    N = len(nodelist)

    fgd = FairGD(G, attr_name)
    out_weights = {label: np.zeros(N) for label in fgd.labels_cnt}

    # if fgd.P is None:
    #     fgd.P = rowNormalize(
    #         nx.to_scipy_sparse_array(G, dtype=np.float64))

    nonzeros = fgd.P.nonzero()

    for i, j in zip(*nonzeros):
        out_weights[fgd.labels[j]][i] += fgd.P[i, j]

    nbrs = {u: list(G.neighbors(u)) for u in G.nodes}
    alias_nodes = {}

    for node in G.nodes():
        unnormalized_probs = [G[node][nbr]['weight'] for nbr in nbrs[node]]
        norm_const = sum(unnormalized_probs)
        normalized_probs = [float(u_prob) / norm_const for u_prob in unnormalized_probs]
        alias_nodes[node] = alias_setup(normalized_probs)

    m = np.zeros(N)
    for i, node in enumerate(G.nodes()):
        cnt_other = 0
        cnt_total = 0
        for _ in range(walk_number):
            # walk = random_walk(G, node, walk_length)
            walk = single_walk(G, walk_length, node, alias_nodes, nbrs) # the alias_node only provided a faster way to perform distributed sampling.
            cnt_total += len(walk)
            for u in walk:
                if G.nodes[u][attr_name] != G.nodes[node][attr_name]:
                    cnt_other += 1
        m[i] = cnt_other / cnt_total
        # assert m[i] != 0
    
    diff = 0
    new_P = fgd.P.copy()

    for i, row in enumerate(fgd.P): # line5
        label_weights = defaultdict(float)
        for j, w in zip(row.indices, row.data):
            ori_label = G.nodes[nodelist[j]][attr_name]
            label = fgd.label_mapping[ori_label]
            label_weights[label] += w * m[j] ** p

        unnormalized_weights = np.zeros(N)
        
        if vanilla: # Using alpha
            if G.nodes[nodelist[i]][attr_name] not in label_weights: # if all neighbors of i has different color than i.
                for j, w in zip(row.indices, row.data):
                    nbr_label_ori = G.nodes[nodelist[j]][attr_name]
                    nbr_label = fgd.label_mapping[nbr_label_ori]
                    if label_weights[nbr_label] == 0:  # why would this be zero?
                        unnormalized_weights[j] = (w / out_weights[nbr_label][i]) / len(label_weights)
                    else:
                        unnormalized_weights[j] = ((w * m[j] ** p) / label_weights[nbr_label]) / len(label_weights) # line 19
            
            else:
                for j, w in zip(row.indices, row.data):
                    nbr_label_ori = G.nodes[nodelist[j]][attr_name]
                    nbr_label = fgd.label_mapping[nbr_label_ori]
                    if nbr_label == fgd.label_mapping[G.nodes[nodelist[i]][attr_name]]:
                        if label_weights[nbr_label] == 0:
                            unnormalized_weights[j] = (1 - alpha) * (w / out_weights[nbr_label][i])
                        else:
                            unnormalized_weights[j] = (1 - alpha) * ((w * m[j] ** p) / label_weights[nbr_label]) # line 11
                    else:
                        if label_weights[nbr_label] == 0:
                            unnormalized_weights[j] = alpha * (w / out_weights[nbr_label][i]) / (len(label_weights) - 1)
                        else:
                            # line 17
                            unnormalized_weights[j] = alpha * ((w * m[j] ** p) / label_weights[nbr_label]) / (len(label_weights) - 1)
        else: # Using phi.
            for j, w in zip(row.indices, row.data):

                nbr_label_ori = G.nodes[nodelist[j]][attr_name]
                nbr_label = fgd.label_mapping[nbr_label_ori]

                if label_weights[nbr_label] == 0:
                    unnormalized_weights[j] = (w / out_weights[nbr_label][i]) * phi[nbr_label]  # todo: phi[nbr_label] 改成了 phi[reindexed_label]
                else:
                    unnormalized_weights[j] = ((w * m[j] ** p) / label_weights[nbr_label]) * phi[nbr_label]
        
        norm_const = np.sum(unnormalized_weights)
        if norm_const > 0:
            unnormalized_weights /= norm_const

        for j, w in zip(row.indices, row.data):
            new_P[i, j] = unnormalized_weights[j]
            diff += (w - unnormalized_weights[j]) ** 2
    # print(f"Memory usage after crosswalk updated P: {memory_usage(-1, interval=0.1, timeout=1)[0]:.2f} MiB")


    init_norm = np.sum(fgd.P ** 2) ** 0.5
    return diff ** 0.5 / init_norm, new_P

def group_pagerank(G, P, personalization=None):
    """
    Return the pagerank scores of each group.
    G: networkx graph
    P: transition matrix
    personalization: the jump vector. If None, using the uniform distribution.
    """


    G_ = nx.DiGraph()
    G_.add_nodes_from(G.nodes(data=True))

    nodelist = list(G.nodes)

    for i, j in zip(*P.nonzero()):
        G_.add_edge(nodelist[i], nodelist[j], weight=P[i, j])

    fgd = FairGD(G_)
    pr = fgd.pagerank(personalization=personalization)
    # group_pr = defaultdict(int)
    group_pr = np.zeros(fgd.n_labels)
    for i in range(len(pr)):
        group_pr[fgd.labels[i]] += pr[i]  #note:label reindexing handeled here
    return group_pr

def twitter_group_pagerank(G, pr, personalization=None):
    '''
    specially for twitter graphs, input variables should be pagerank vector, not new P.
    '''

    G_ = nx.DiGraph()
    G_.add_nodes_from(G.nodes(data=True))

    fgd = FairGD(G_)  # no self.P constructed. Will there be an error?

    group_pr = np.zeros(fgd.n_labels)
    for i in range(len(pr)):
        group_pr[fgd.labels[i]] += pr[i]  #note:label reindexing handeled here
    return group_pr


def pagerank_numpy(P, gamma=0.15, personalization=None, max_iter=80, tol=1e-5):

    alpha = 1 - gamma
    N = P.shape[0]
    # Ensure P is a NumPy float array
    P = np.array(P, dtype=float)
    # Compute row sums and identify sink nodes
    row_sum = P.sum(axis=1)
    sinks = (row_sum == 0)
    # Avoid division by zero by temporarily setting zero sums to 1
    row_sum[row_sum == 0] = 1.0
    # Normalize rows of P to make it row-stochastic
    P = P / row_sum[:, np.newaxis]

    # Prepare restart (teleport) vector
    if personalization is None:
        restart_vec = np.ones(N) / N
    else:
        restart_vec = np.array(personalization, dtype=float)
        if restart_vec.sum() == 0:
            raise ZeroDivisionError("Personalization vector sum is zero")
        restart_vec = restart_vec / restart_vec.sum()

    # Initialize rank vector
    x = np.ones(N) / N

    # Power iteration
    for _ in range(max_iter):
        x_last = x.copy()
        # Update x: dense matrix-vector multiply + sink + teleportation
        x = alpha * (x.dot(P) + x[sinks].sum() * restart_vec) + gamma * restart_vec
        # Check convergence (L1 norm)
        if np.abs(x - x_last).sum() < tol * N:
            return x

    raise RuntimeError("Power iteration failed to converge")


def get_pagerank(G, P, personalization=None):

    G_ = nx.DiGraph()
    G_.add_nodes_from(G.nodes(data=True))


    nodelist = list(G.nodes)

    for i, j in zip(*P.nonzero()):
        G_.add_edge(nodelist[i], nodelist[j], weight=P[i, j])


    fgd = FairGD(G_)
    pr = fgd.pagerank(personalization=personalization)

    return pr, fgd


def fair_loss(G, P, target, personalization=None):
    group_pr = group_pagerank(G, P, personalization=personalization)
    return sum((group_pr[label] - target[label]) ** 2 for label in target) / len(target)

def cross_loss(G, P, target):
    fgd = FairGD(G)
    starts = {label: np.zeros(len(G)) for label in target} # restart vector dict for each group

    for i, u in enumerate(G.nodes): # note: G.nodes generate the same node ordering as that of fgd.P. so you can do the enumeration here, it is valid
        ori_label = G.nodes[u]["label"]
        reindexed_label = fgd.label_mapping[ori_label]
        starts[reindexed_label][i] = 1

    loss = 0
    for label in target:
        starts[label] /= np.sum(starts[label])
        loss += fair_loss(G, P, target, starts[label])
    return loss/len(target) #


def cross_loss_twitter(G, numpy_P, target):
    fgd = FairGD(G)
    starts = {label: np.zeros(len(G)) for label in target} # restart vector dict for each group

    for i, u in enumerate(G.nodes): # note: G.nodes generate the same node ordering as that of fgd.P. so you can do the enumeration here, it is valid
        ori_label = G.nodes[u]["label"]
        reindexed_label = fgd.label_mapping[ori_label]
        starts[reindexed_label][i] = 1

    loss = 0
    for label in target:
        starts[label] /= np.sum(starts[label])
        this_pr_vec = pagerank_numpy(P = numpy_P, personalization=starts[label])
        group_pr_vec = twitter_group_pagerank(G = G, pr = this_pr_vec)
        loss += sum((group_pr_vec[label] - target[label]) ** 2 for label in target) / len(target)

    return loss/len(target)




def random_walk(G, start, walk_length):
    walk = [start]
    for _ in range(walk_length):
        u = walk[-1]
        if G.out_degree(u) == 0:
            break

        prob = np.zeros(G.out_degree(u))
        for i, n in enumerate(G.neighbors(u)):
            prob[i] = G.edges[u, n]["weight"]
        prob /= np.sum(prob)

        walk.append(np.random.choice(list(G.neighbors(u)), p=prob))

    return walk

# The followings are for crosswalk

def single_walk(G, walk_length, start_node, alias_nodes, nbrs):
    '''
    Simulate a random walk from start node.
    '''
    alias_nodes = alias_nodes
    walk = [start_node]

    while len(walk) < walk_length:
        cur = walk[-1]
        cur_nbrs = nbrs[cur]
        if len(cur_nbrs) > 0:
            walk.append(nbrs[cur][alias_draw(*alias_nodes[cur])])
        else:
            break
    return walk

def alias_setup(probs):
    '''
    Compute utility lists for non-uniform sampling from discrete distributions.
    Refer to https://hips.seas.harvard.edu/blog/2013/03/03/the-alias-method-efficient-sampling-with-many-discrete-outcomes/
    for details
    '''
    K = len(probs)
    q = np.zeros(K)
    J = np.zeros(K, dtype=np.int64)

    smaller = []
    larger = []
    for kk, prob in enumerate(probs):
        q[kk] = K * prob
        if q[kk] < 1.0:
            smaller.append(kk)
        else:
            larger.append(kk)

    while len(smaller) > 0 and len(larger) > 0:
        small = smaller.pop()
        large = larger.pop()

        J[small] = large
        q[large] = q[large] + q[small] - 1.0
        if q[large] < 1.0:
            smaller.append(large)
        else:
            larger.append(large)

    return J, q

def alias_draw(J, q):
    '''
    Draw sample from a non-uniform discrete distribution using alias sampling.
    return a index of the list, from which to draw the sample.
    '''
    K = len(J)

    kk = int(np.floor(np.random.rand() * K))
    if np.random.rand() < q[kk]:
        return kk
    else:
        return J[kk]
