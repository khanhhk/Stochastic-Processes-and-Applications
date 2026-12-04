import numpy as np



def random_walk(G, v):
    while True:
        yield int(v)
        v = np.random.choice(list(G.neighbors(v)))

