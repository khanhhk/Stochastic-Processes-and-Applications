from experiments_eff_res import *



x = utils.to_dataset({
    "graph_type": ["football"],
    "num_random_walks": np.linspace(10, 100, 10, dtype=int),
    "delete": [True, False],
    "seed": range(5),
})

plot_eff_res(x, "num_random_walks", "error", verbose=False, groups="delete")


