import numpy as np
from fairGD import FairGD
from matplotlib import pyplot as plt
import os

import networkx as nx

def read_graph(name, with_attr=True):
    G = nx.DiGraph()

    labels = set()

    # Read node attributes if with_attr is True
    if with_attr:
        with open(f"data/{name}/{name}.attr") as f:
            while True:
                line = f.readline()
                if not line:
                    break
                if line[0] == "#":
                    continue
                u, label = line.split()
                label = int(label)
                labels.add(label)
                G.add_node(int(u), label=label)


    # Read edges from the links file
    with open(f"data/{name}/{name}.links") as f:
        while True:
            line = f.readline()
            if not line:
                break
            if line[0] == "#":
                continue
            u, v = line.split()
            G.add_edge(int(u), int(v), weight=1)

    return G



def dataloader(dataset_name):
    np.random.seed(0)

    if dataset_name == 'mind': # load via nx.read_graph directlu
        G = nx.read_gexf('./data/mind/mind.gexf')
        for node in G.nodes:
            G.nodes[node]['label'] = G.nodes[node]['label']


    elif dataset_name == 'karate':
        G = nx.karate_club_graph()
        club_map = {'Mr. Hi': 0, 'Officer': 1}
        for node in G.nodes:
            G.nodes[node]['label'] = club_map[G.nodes[node]['club']]
        G = nx.DiGraph(G)

    else:
        G = read_graph(dataset_name) # if two labels, already re-indexed

    if dataset_name == "books":  # books dataset is undirectional
        G = nx.Graph(G)
        G = nx.DiGraph(G)

    fgd = FairGD(G)
    proportion = {}
    for label in fgd.labels_cnt:
        proportion[label] = fgd.labels_cnt[label] / fgd.N
    print('proportion of each group: ',proportion)


    # Basic statistics
    print("Number of nodes: ", G.number_of_nodes())
    print("Number of edges: ", G.number_of_edges())

    rs = np.zeros((fgd.n_labels, fgd.N))
    for group_idx in range(fgd.n_labels):
        print(f"Ratio of nodes in group {group_idx}: {fgd.labels_cnt[group_idx] / fgd.N}")
        rs[group_idx] = np.where(fgd.labels == group_idx, 1, 0)

    print(f"{dataset_name} initial Group pagerank: {fgd.getGroupPagerank(rs)}")

    return G

def ensure_folder_exists(folder_path):
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
        print(f"Folder '{folder_path}' created.")
    else:
        pass

def keep_decimal(k):
    def format_func(x, pos):
        return f'%.{k}f' % x
    return format_func


from matplotlib.ticker import FuncFormatter

def keep_decimal(places):
    # Helper function to format the y-axis with specified decimal places
    return lambda x, pos: f'{x:.{places}f}'

def format_y_ticks(value, _):
    if value == 0:
        return '0'  # Keep zero as "0"
    if value == 0.05:
        return '0.05'
    # Determine the number of decimals based on the magnitude of the value
    elif abs(value) < 0.001:
        return f'{value:.2f}'  # 5 decimal places for very small values
    elif abs(value) < 0.1:
        return f'{value:.2f}'  # 3 decimal places for small values
    else:
        return f'{value:.2f}'  # 2 decimal places otherwise



def visualize_loss_n_wdiff(dataset_name, A, figname, legend_location, ylabel, phi_list, Method_order, fig_folder):

    print('method order: ', Method_order)



    color_index_map = [0,1,2,3,4,5,6]


    length = A.shape[0]  # num of rows represent num of phi to visualize
    num_method = A.shape[1]

    # Generate a color map
    colors = plt.cm.get_cmap('tab10', 9)
    markers = ['o', '^', 'p', 'x', '<', '>', 'h','o','p']

    # Set the font properties
    plt.rc('font', family='Times New Roman', size=10)
    plt.rc('text', usetex=False)


    if dataset_name =='books':
        fig, ax = plt.subplots(figsize=(3, 3))
    else:
        fig, ax = plt.subplots(figsize=(2.9, 3))


    for color_index in range(num_method):

        linewidth = 1
        markersize = 8

        plt.plot(phi_list, A[:, color_index], '-', linewidth=linewidth, label=Method_order[color_index], color = colors(color_index),
                 marker=markers[color_index], markersize=markersize, markerfacecolor='none')


    # Add axis labels and title
    plt.xlabel('$\phi$')

    if dataset_name == 'books':
        plt.ylabel(ylabel)

    plt.gca().yaxis.set_major_formatter(FuncFormatter(keep_decimal(2)))

    for spine in ax.spines.values():
        spine.set_edgecolor('gray')
        spine.set_linewidth(0.5)

    # Set x-axis ticks to be spaced from 0.1 to 1 in increments of 0.1
    plt.xticks(np.arange(0.1, 1, 0.1))
    ax.yaxis.set_major_formatter(FuncFormatter(format_y_ticks))

    filename = f'{fig_folder}/' + figname
    print(filename)
    plt.savefig(filename, bbox_inches='tight', pad_inches=0)
    # plt.show()


def visualize_loss_n_wdiff_only_legend(A, figname, legend_location, ylabel, phi_list, Method_order, fig_folder, Adapt=False):

    if Adapt:
        Method_order = ['$AdaptGD$', '$AdaptGD$(0.1,0.1$)',
                        '$AdaptGD$(0.5,0.1$)',
                        '$LFPR_U$', '$LFPR_N$',
                        '$FairWalk$', '$CrossWalk$']


    else:
        Method_order = ['$FairGD$', '$FairGD$(0.1,0.1$)',
                        '$FairGD$(0.5,0.1$)',
                        '$LFPR_U$', '$LFPR_N$',
                        '$FairWalk$', '$CrossWalk$']

    color_index_map = [0, 1, 2, 3, 4, 5, 6]

    length = A.shape[0]  # num of rows represent num of phi to visualize
    num_method = A.shape[1]

    # Generate a color map
    colors = plt.cm.get_cmap('tab10', 9)
    markers = ['o', '^', 'p', 'x', '<', '>', 'h','o','p']

    # Set the font properties
    plt.rc('font', family='Times New Roman', size=10)
    plt.rc('text', usetex=False)


    fig, ax = plt.subplots(figsize=(15, 0.4))

    for j in range(num_method):
        method = Method_order[j]
        # method_index = method_names.index(method)
        color_index = color_index_map[j]
        print(method, color_index)
        linewidth = 1
        markersize = 7


        plt.plot([],[], '-', linewidth=linewidth, label=method, color = colors(color_index),
                 marker=markers[color_index], markersize=markersize, markerfacecolor='none')



    legend_location = 'center'

    n_column = 1
    plt.legend(fontsize=13, borderpad=0.3, handletextpad=0.3, labelspacing=0.2,
               loc=legend_location, ncol=7, columnspacing=0.5,
               prop={'family': 'Times New Roman'}, framealpha=0.5)

    ax.axis('off')  # Turn off the axis

    # Add axis labels and title
    plt.xlabel('$\phi$')
    plt.ylabel(ylabel)

    plt.gca().yaxis.set_major_formatter(FuncFormatter(keep_decimal(2)))

    for spine in ax.spines.values():
        spine.set_edgecolor('gray')
        spine.set_linewidth(0.5)

    # Set x-axis ticks to be spaced from 0.1 to 1 in increments of 0.1
    plt.xticks(np.arange(0.1, 1, 0.1))
    ax.yaxis.set_major_formatter(FuncFormatter(format_y_ticks))

    filename = f'{fig_folder}/' + figname
    print(filename)
    plt.savefig(filename, bbox_inches='tight', pad_inches=0)
    # plt.show()






