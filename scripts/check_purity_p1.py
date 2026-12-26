import sys
from pathlib import Path
import numpy as np

ROOT = Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.falsification import density_matrix_diagnostics
from src.graph_maxcut import exact_maxcut, random_regular_or_erdos_graph
from src.qaoa_density import run_qaoa_noisy

n_nodes = 5
edges = random_regular_or_erdos_graph(n_nodes, edge_prob=0.55, seed=100)
_, opt = exact_maxcut(n_nodes, edges)

gammas = np.array([0.8])
betas = np.array([0.4])

print(f"Graph edges={len(edges)}, exact_maxcut={opt}")
for p_dep in [0.0, 0.05, 0.15]:
    cut, rho = run_qaoa_noisy(n_nodes, edges, gammas, betas, p_dephase=p_dep)
    diag = density_matrix_diagnostics(rho)
    purity = float(np.real(np.trace(rho @ rho)))
    off_diag_norm = float(np.linalg.norm(rho - np.diag(np.diag(rho))))
    print(
        f"p_dephase={p_dep:.2f} | cut={cut:.4f} (ratio={cut/opt:.4f}) | "
        f"purity={purity:.4f} | off_diag_norm={off_diag_norm:.4f} | "
        f"trace_err={abs(diag['trace']-1.0):.2e}"
    )