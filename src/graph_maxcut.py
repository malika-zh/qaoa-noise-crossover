from itertools import product
import numpy as np


def random_regular_or_erdos_graph(n_nodes: int, edge_prob: float = 0.5, seed: int = 42) -> list[tuple[int, int, float]]:
    rng = np.random.default_rng(seed)
    edges = []
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if rng.random() < edge_prob:
                edges.append((i, j, 1.0))
    if not edges:
        edges.append((0, 1, 1.0))
    return edges


def exact_maxcut(n_nodes: int, edges: list[tuple[int, int, float]]) -> tuple[int, float]:
    """Brute-force optimum for small graphs (N <= 10)."""
    best_bits = 0
    best_val = -1.0
    for mask in range(1 << n_nodes):
        val = 0.0
        for u, v, w in edges:
            bu = (mask >> u) & 1
            bv = (mask >> v) & 1
            if bu != bv:
                val += w
        if val > best_val:
            best_val = val
            best_bits = mask
    return best_bits, best_val


def greedy_maxcut(n_nodes: int, edges: list[tuple[int, int, float]], seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_nodes)
    side = np.zeros(n_nodes, dtype=int)
    for node in order:
        gain_0 = sum(w for u, v, w in edges if (u == node and side[v] == 1) or (v == node and side[u] == 1))
        gain_1 = sum(w for u, v, w in edges if (u == node and side[v] == 0) or (v == node and side[u] == 0))
        side[node] = 1 if gain_1 > gain_0 else 0
    return sum(w for u, v, w in edges if side[u] != side[v])