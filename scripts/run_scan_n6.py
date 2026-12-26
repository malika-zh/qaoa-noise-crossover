import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.falsification import density_matrix_diagnostics
from src.graph_maxcut import exact_maxcut, greedy_maxcut, random_regular_or_erdos_graph
from src.qaoa_density import run_qaoa_noisy

n_nodes = 6
depths = [1, 2, 3]
noise_levels = [0.0, 0.02, 0.05, 0.10, 0.20]
n_graphs = 10
n_restarts = 4
maxiter = 100
rows = []

for p in depths:
    for p_dep in noise_levels:
        ratios_q = []
        ratios_g = []
        purities = []
        min_traces = []

        for g_idx in range(n_graphs):
            edges = random_regular_or_erdos_graph(n_nodes, edge_prob=0.65, seed=500 + g_idx)
            _, opt = exact_maxcut(n_nodes, edges)
            greedy_val = greedy_maxcut(n_nodes, edges, seed=600 + g_idx)

            rng = np.random.default_rng(700 + g_idx)
            best_cut = -1.0
            best_rho = None

            for _ in range(n_restarts):
                x0 = np.concatenate([
                    rng.uniform(0.0, np.pi, size=p),
                    rng.uniform(0.0, 0.5 * np.pi, size=p),
                ])

                def objective(params: np.ndarray) -> float:
                    gammas = params[:p]
                    betas = params[p:]
                    cut, _ = run_qaoa_noisy(n_nodes, edges, gammas, betas, p_dephase=p_dep)
                    return -cut

                res = minimize(
                    objective,
                    x0=x0,
                    method="COBYLA",
                    options={"maxiter": maxiter, "rhobeg": 0.35},
                )
                cut_opt, rho_opt = run_qaoa_noisy(
                    n_nodes, edges, res.x[:p], res.x[p:], p_dephase=p_dep
                )
                if cut_opt > best_cut:
                    best_cut = cut_opt
                    best_rho = rho_opt

            diag = density_matrix_diagnostics(best_rho)
            min_traces.append(abs(diag["trace"] - 1.0))
            purities.append(float(np.real(np.trace(best_rho @ best_rho))))
            ratios_q.append(best_cut / max(opt, 1e-9))
            ratios_g.append(greedy_val / max(opt, 1e-9))

        arr_q = np.array(ratios_q)
        arr_g = np.array(ratios_g)
        rows.append({
            "n_nodes": n_nodes,
            "depth_p": p,
            "p_dephase": p_dep,
            "qaoa_ratio_mean": float(arr_q.mean()),
            "qaoa_ratio_ci95": float(1.96 * arr_q.std(ddof=1) / np.sqrt(len(arr_q))),
            "greedy_ratio_mean": float(arr_g.mean()),
            "crossover_gap_q_minus_g": float(arr_q.mean() - arr_g.mean()),
            "purity_mean": float(np.mean(purities)),
            "max_trace_err": float(max(min_traces)),
        })
        print(f"n=6, p={p}, noise={p_dep} done", flush=True)

df = pd.DataFrame(rows)
df.to_csv("crossover_summary_n6.csv", index=False)
print(df.to_string(index=False))