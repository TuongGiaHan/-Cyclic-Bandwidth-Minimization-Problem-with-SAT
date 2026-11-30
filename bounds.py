"""Cận dưới và cận trên của B_c(G)."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee

from core.verify import cyclic_bandwidth


def lower_bound(graph):
    if graph.m == 0:
        return 0
    return max(1, (max(graph.degrees()) + 1) // 2)


def rcm_labeling(graph):
    n = graph.n
    if graph.m == 0:
        return list(range(n))
    u = np.array([e[0] for e in graph.edges] + [e[1] for e in graph.edges])
    v = np.array([e[1] for e in graph.edges] + [e[0] for e in graph.edges])
    adjacency = csr_matrix((np.ones(len(u), dtype=np.int8), (u, v)), shape=(n, n))
    order = reverse_cuthill_mckee(adjacency, symmetric_mode=True)   # order[i] = đỉnh ở vị trí i
    pos = [0] * n
    for i, vertex in enumerate(order.tolist()):
        pos[vertex] = i
    return pos


def initial_upper_bound(graph):
    pos = rcm_labeling(graph)
    return cyclic_bandwidth(graph, pos), pos
