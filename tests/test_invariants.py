import numpy as np
from src.falsification import density_matrix_diagnostics
from src.graph_maxcut import exact_maxcut, random_regular_or_erdos_graph
from src.qaoa_density import run_qaoa_noisy


def test_density_matrix_invariants_under_noise():
    edges = random_regular_or_erdos_graph(n_nodes=4, edge_prob=0.6, seed=7)
    gammas = np.array([0.4, 0.2])
    betas = np.array([0.3, 0.5])
    _, rho = run_qaoa_noisy(4, edges, gammas, betas, p_dephase=0.08)
    diag = density_matrix_diagnostics(rho)
    assert diag["trace_ok"]
    assert diag["herm_ok"]
    assert diag["psd_ok"]


def test_exact_maxcut_bounds_qaoa_noiseless():
    edges = random_regular_or_erdos_graph(n_nodes=4, edge_prob=0.7, seed=11)
    _, opt_val = exact_maxcut(4, edges)
    gammas = np.array([0.5])
    betas = np.array([0.3])
    cut, _ = run_qaoa_noisy(4, edges, gammas, betas, p_dephase=0.0)
    assert cut <= opt_val + 1e-9