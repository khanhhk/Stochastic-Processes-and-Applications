# note: here spearman coefficient is computed, graph structure is visualized
import numpy as np
from tqdm import tqdm
from utility import dataloader
from fairGD import FairGD
from scipy.stats import spearmanr, kendalltau
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import pickle
import os
from scipy.sparse import load_npz

# Global variable to store the FIRST layout we generate
_fixed_layout = None



def get_node_positions(P, w, g, layout_seed=82):
    """
    Helper function to see current node positions so you know where to move them
    """
    global _fixed_layout
    # Generate layout if needed (same logic as main function)
    if _fixed_layout is None:
        num_nodes = len(w)
        G = nx.Graph()
        for i in range(num_nodes):
            G.add_node(i, size=w[i], group=g[i])
        for i in range(num_nodes):
            for j in range(i + 1, num_nodes):
                if P[i, j] > 0:
                    G.add_edge(i, j, weight=P[i, j])

        np.random.seed(layout_seed)
        import random
        random.seed(layout_seed)
        pos = nx.spring_layout(G, seed=layout_seed, k=0.15, iterations=50)
        _fixed_layout = pos.copy()

    return _fixed_layout.copy()


def visualize_graph_karate(P, w, g, filename, layout_seed=72, manual_positions=None):
    """
    SOLUTION: Apply manual adjustments AFTER layout is completely generated
    This preserves the original layout and only moves the specified nodes
    """
    seed = 55

    current_pos = get_node_positions(P, w, g, layout_seed=seed)

    # To see just specific nodes:
    nodes_to_check = [0,11]  # Replace with your problem node indices
    # print("Current positions of problematic nodes:")
    for node in nodes_to_check:
        if node in current_pos:
            x, y = current_pos[node]
            # print(f'{node}:{(x, y)},')

    right_shift, up_shift = 0.3,0.1
    # 2. Create manual adjustments based on what you see
    manual_positions = {
        4: (-0.41086372393579457+right_shift, 0.7636105524453339),
        5: (-0.6032992179422542+right_shift, 0.7157189170635154),
        6: (-0.5641531919184133+right_shift, 0.6230621014498006),
        10: (-0.47743490310524145+right_shift, 0.877799889329229),
        16: (-0.8139757287199262+0.4, 0.5729261224179651),

        8: (0.03, 0.0740889946591231),
        11: (-0.03199143055122149, 0.9999999999999999),
        17: (0.556141764116647-right_shift, 0.0540313012321245),
        12: (0.4721768322401433-up_shift, 0.738588304131003),
        24: (0.4123702722421167, -0.3663918656508704)
    }


    global _fixed_layout

    num_nodes = len(w)
    G = nx.Graph()

    # Add nodes with size and group info
    for i in range(num_nodes):
        G.add_node(i, size=w[i], group=g[i])

    # Add edges with weights
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            if P[i, j] > 0:
                G.add_edge(i, j, weight=P[i, j])

    # Generate COMPLETE layout first (without any manual interference)
    if _fixed_layout is None:
        # print("🔄 Generating complete base layout first")
        np.random.seed(layout_seed)
        import random
        random.seed(layout_seed)

        # Generate the FULL layout without any manual positions
        pos = nx.spring_layout(G, seed=layout_seed, k=1.5, iterations=200)
        _fixed_layout = pos.copy()
        # print(f"✅ Base layout locked! Node 0 position: {_fixed_layout[0]}")
    else:
        pass
        # print("♻️  Using fixed base layout")

    # Start with the complete original layout
    pos = _fixed_layout.copy()

    # NOW apply manual adjustments (this happens AFTER layout generation)
    if manual_positions:
        # print(f"🎯 Applying manual position overrides to {len(manual_positions)} nodes:")
        for node_idx, new_pos in manual_positions.items():
            if node_idx in pos:
                old_pos = pos[node_idx]
                pos[node_idx] = new_pos
                # print(
                #     f"   Node {node_idx}: ({old_pos[0]:.3f}, {old_pos[1]:.3f}) → ({new_pos[0]:.3f}, {new_pos[1]:.3f})")
            else:
                pass
                # print(f"   ⚠️  Warning: Node {node_idx} not found in graph")

    # Node sizes: use sqrt scaling to compress range
    node_sizes = 4500 * np.sqrt(w - w.min()) / (np.sqrt(w.max() - w.min()) + 1e-5) + 300

    # Edge widths: use sqrt scaling as well
    edge_weights = [G[u][v]['weight'] for u, v in G.edges()]
    ew = np.array(edge_weights)
    edge_widths = 10 * np.sqrt(ew - ew.min()) / (np.sqrt(ew.max() - ew.min()) + 1e-5) + 1

    edge_alpha = 0.3
    if 'lfu' in filename or 'lfn' in filename:
        edge_alpha = 0.1

    unique_groups = [0,1]
    base_colors = ['red', 'darkviolet']
    color_map = {group: base_colors[i % 2] for i, group in enumerate(unique_groups)}
    node_colors = [color_map[g[i]] for i in G.nodes()]

    # Plot with zero padding
    fig, ax = plt.subplots(figsize=(8, 8))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.margins(0)

    positions = np.array(list(pos.values()))
    x_min, x_max = positions[:, 0].min(), positions[:, 0].max()
    y_min, y_max = positions[:, 1].min(), positions[:, 1].max()
    buffer = 0.05
    ax.set_xlim(x_min - buffer, x_max + buffer)
    ax.set_ylim(y_min - buffer, y_max + buffer)

    nx.draw_networkx_edges(G, pos, width=edge_widths, alpha=edge_alpha, ax=ax)
    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color=node_colors, alpha=0.6, ax=ax)


    nx.draw_networkx_labels(
        G, pos,
        font_size=20,
        font_color='black',
        bbox=dict(facecolor='none', alpha=0.5, edgecolor='none', boxstyle='circle,pad=0.1'),
        ax=ax
    )

    ax.axis('off')
    plt.savefig(filename, format='pdf', bbox_inches='tight', pad_inches=0)
    plt.show()
    # plt.close()




def get_ranking_coefficient(original_labeled_rank, new_labeled_rank,labels_cnt, N):
    average_efficent1, average_efficient2 = 0, 0

    for label in tqdm(new_labeled_rank):
        rank_ori = original_labeled_rank[label]
        rank_new = new_labeled_rank[label]
        coefficient1= spearmanr(rank_ori, rank_new).correlation
        average_efficent1 += coefficient1 * labels_cnt[label] / N

    return average_efficent1, None


def parse_method_and_suffix(entry):
    if '(' in entry and entry.endswith(')'):
        method, param_str = entry.split('(', 1)
        suffix = f"({param_str}"
        method = method.strip()
    else:
        method = entry.strip()
        suffix = ""
    return method, suffix


def produce_spearman_coefficient_4_pagerank(args,baseline_list):  # default for just one dataset

    visualization_seed = 42


    G = dataloader(args.dataset_name)

    # if args.dataset_name == 'books':
    selfG = nx.DiGraph(G)
    P = nx.to_numpy_array(selfG)
    maximum_node_degree = np.max(np.sum(P,axis=1))
    print('maximum_node_degree of the book dataset:', maximum_node_degree)

    fgd = FairGD(G)

    group_indicator_matrix = np.zeros((fgd.n_labels, fgd.N),
                                      dtype=np.float64)  # group indicator, row i is multi-hot vector represennting group i

    for group_idx in range(fgd.n_labels):
        group_indicator_matrix[group_idx] = np.where(fgd.labels == group_idx, 1, 0)

    oriPrVec = np.load(f'{args.revised_res_folder}/{args.dataset_name}_oriPrVec.npy')

    old_label_rank = {}
    for label in fgd.labels_cnt.keys():  # labels are integers starting from 0
        this_label_ranks = [oriPrVec[idx] for idx in range(fgd.N) if group_indicator_matrix[label][idx] == 1]
        old_label_rank[label] = np.argsort(this_label_ranks)


    sol_matrix = np.zeros((len(args.phi_list), len(baseline_list)))

    for i, phi in enumerate(args.phi_list):

        for baseidx, baseline in enumerate(baseline_list):

            if 'fgd' in baseline:  # this is so chubby...
                prefix = f"{args.revised_res_folder}/{args.dataset_name}_{phi:.1f}_"
                method, suffix = parse_method_and_suffix(baseline)
                fp_newP = f"{prefix}{method}{suffix}_newP.npz"
                fp_newpr = f"{prefix}{method}{suffix}_newPrVec.npy"
            else:
                fp_newP = f'{args.revised_res_folder}/{args.dataset_name}_{phi:.1f}_newP_{baseline}.npz'
                fp_newpr = f'{args.revised_res_folder}/{args.dataset_name}_{phi:.1f}_newPrVec_{baseline}.npy'

            new_pr = np.load(fp_newpr)
            new_label_rank = {}
            for label in fgd.labels_cnt.keys():  # labels are integers starting from 0
                this_label_ranks = [new_pr[idx] for idx in range(fgd.N) if group_indicator_matrix[label][idx] == 1]
                new_label_rank[label] = np.argsort(this_label_ranks)

            average_spearman_coefficient, _ = get_ranking_coefficient(old_label_rank, new_label_rank, fgd.labels_cnt, fgd.N)
            sol_matrix[i][baseidx] = average_spearman_coefficient

    np.save(f'result/{args.dataset_name}_spearman.npy', sol_matrix)

    print_flag = 1
    if print_flag:
        print('printing averge spearman for pagerank')
        print(baseline_list)
        print(sol_matrix)

def visualization_karate_graph(args):  # default for just one dataset

    visualization_seed = 42
    if args.dataset_name in ['books','slashdot']:
            baseline_list = ['fw', 'cw', 'fgd', 'fgd(0.1,0.1)', 'fgd(0.5,0.1)', 'adaptfgd', 'adaptfgd(0.1,0.1)', 'adaptfgd(0.5,0.1)']
    else:
        baseline_list = ['fw', 'cw', 'lfu', 'lfn','fgd', 'fgd(0.10,0.05)', 'fgd(0.10,0.10)', 'adaptfgd', 'adaptfgd(0.10,0.10)', 'adaptfgd(0.10,0.05)']


    G = dataloader(args.dataset_name)


    selfG = nx.DiGraph(G)
    P = nx.to_numpy_array(selfG)
    maximum_node_degree = np.max(np.sum(P,axis=1))
    print('maximum_node_degree of the book dataset:', maximum_node_degree)

    fgd = FairGD(G)

    group_indicator_matrix = np.zeros((fgd.n_labels, fgd.N),
                                      dtype=np.float64)  # group indicator, row i is multi-hot vector represennting group i

    for group_idx in range(fgd.n_labels):
        group_indicator_matrix[group_idx] = np.where(fgd.labels == group_idx, 1, 0)

    oriPrVec = np.load(f'{args.revised_res_folder}/{args.dataset_name}_oriPrVec.npy')
    if args.dataset_name == 'karate':
        oriP = load_npz(f'{args.revised_res_folder}/{args.dataset_name}_oriP.npz')

        num_edges = np.count_nonzero(oriP.toarray())

        group_pr = np.zeros(fgd.n_labels)
        for iiii in range(len(oriPrVec)):
            group_pr[fgd.labels[iiii]] += oriPrVec[iiii]
        print('original pagerank: ', group_pr, 'num_edges = ',num_edges)

        visualize_graph_karate(oriP, oriPrVec, fgd.labels, f'fig/karate_origin.pdf', layout_seed=visualization_seed)

    old_label_rank = {}
    for label in fgd.labels_cnt.keys():  # labels are integers starting from 0
        this_label_ranks = [oriPrVec[idx] for idx in range(fgd.N) if group_indicator_matrix[label][idx] == 1]
        old_label_rank[label] = np.argsort(this_label_ranks)

    for i, phi in enumerate(args.phi_list):

        for baseidx, baseline in enumerate(baseline_list):

            if 'fgd' in baseline:  # this is so chubby...
                prefix = f"{args.revised_res_folder}/{args.dataset_name}_{phi:.1f}_"
                method, suffix = parse_method_and_suffix(baseline)
                fp_newP = f"{prefix}{method}{suffix}_newP.npz"
                fp_newpr = f"{prefix}{method}{suffix}_newPrVec.npy"
            else:
                fp_newP = f'{args.revised_res_folder}/{args.dataset_name}_{phi:.1f}_newP_{baseline}.npz'
                fp_newpr = f'{args.revised_res_folder}/{args.dataset_name}_{phi:.1f}_newPrVec_{baseline}.npy'

            new_pr = np.load(fp_newpr)


            if phi == 0.1 and args.dataset_name == 'karate':
                new_P = load_npz(fp_newP).toarray()
                num_edges = np.count_nonzero(new_P)
                group_pr = np.zeros(fgd.n_labels)
                for iiii in range(len(new_pr)):
                    group_pr[fgd.labels[iiii]] += new_pr[iiii]

                print(f'{baseline} new pagerank: ', group_pr, 'num of edges ', num_edges)
                visualize_graph_karate(new_P, new_pr, fgd.labels, f'fig/{args.dataset_name}_{baseline}_visualization.pdf', layout_seed=visualization_seed )


def sparse_argsort_rows(P, zeros_first=True):
    print('inside sparse sorting function')
    n_rows, n_cols = P.shape
    result = np.empty((n_rows, n_cols), dtype=np.int32)

    for i in range(n_rows):
        start, end = P.indptr[i], P.indptr[i + 1]
        cols = P.indices[start:end]
        vals = P.data[start:end]

        if zeros_first:
            zero_cols = np.setdiff1d(np.arange(n_cols), cols, assume_unique=True)
            nz_order = cols[np.argsort(vals, kind='stable')]
            full_order = np.concatenate([zero_cols, nz_order])
        else:
            nz_order = cols[np.argsort(vals, kind='stable')]
            zero_cols = np.setdiff1d(np.arange(n_cols), cols, assume_unique=True)
            full_order = np.concatenate([nz_order, zero_cols])

        result[i] = full_order

    return result


def produce_spearman_coefficient_4_edge_weights(args,baseline_list):  # default for just one dataset

    G = dataloader(args.dataset_name)
    fgd = FairGD(G)


    oriP = load_npz(f'{args.revised_res_folder}/{args.dataset_name}_oriP.npz') # this is a dense numpy array.
    ori_edgeWeight_rank = {}

    if args.dataset_name == 'slashdot':
        each_row_ranking = sparse_argsort_rows(oriP) # specially designed for large graph
        ori_edgeWeight_rank = {i: each_row_ranking[i] for i in range(len(each_row_ranking))}
    else:
        for node_idx in range(fgd.N):
            edge_weights = oriP.toarray()[node_idx]
            ori_edgeWeight_rank[node_idx] = np.argsort(edge_weights)

    sol_matrix = np.zeros((len(args.phi_list), len(baseline_list)))

    for i, phi in enumerate(args.phi_list):

        for baseidx, baseline in enumerate(baseline_list):

            if 'fgd' in baseline:  # this is so chubby...but everything from fgd is saved as np array
                prefix = f"{args.revised_res_folder}/{args.dataset_name}_{phi:.1f}_"
                method, suffix = parse_method_and_suffix(baseline)
                fp_newP = f"{prefix}{method}{suffix}_newP.npz"
            else:
                fp_newP = f'{args.revised_res_folder}/{args.dataset_name}_{phi:.1f}_newP_{baseline}.npz'

            newP = load_npz(fp_newP)
            new_edgeWeight_rank = {}

            if args.dataset_name == 'slashdot':
                each_row_ranking = sparse_argsort_rows(newP)
                new_edgeWeight_rank = {i: each_row_ranking[i] for i in range(len(each_row_ranking))}
            else:
                for node_idx in range(fgd.N):
                    edge_weights = newP.toarray()[node_idx]
                    new_edgeWeight_rank[node_idx] = np.argsort(edge_weights)

            node_cnts = {node_idx:1 for node_idx in range(fgd.N)}
            average_spearman_coefficient, _ = get_ranking_coefficient(ori_edgeWeight_rank, new_edgeWeight_rank, node_cnts, fgd.N)
            sol_matrix[i][baseidx] = average_spearman_coefficient

    np.save(f'result/{args.dataset_name}_spearman_4_edges.npy', sol_matrix)

    print_flag = 1
    if print_flag:
        print('printing average spearman coefficient for pernode edge weights ')
        print(sol_matrix)
