# Noisy QAOA Crossover Diagnostics for Max-Cut

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-einsum-013243?logo=numpy)](https://numpy.org/)
[![SciPy](https://img.shields.io/badge/SciPy-COBYLA-8CAAE6?logo=scipy)](https://scipy.org/)
[![Tests](https://img.shields.io/badge/pytest-2%20passed-2ea44f)](tests/test_invariants.py)

Density-matrix diagnostic study of **noisy QAOA** on **Max-Cut**, quantifying where quantum approximation ratios fall behind a classical greedy heuristic under single-qubit dephasing—and separating **observable cost metrics** from **quantum state coherence**.

## Key Takeaways

- **Coherence collapses before cost does (on fixed angles):** At `n=5`, `p=1` with fixed parameters, dephasing (`p_dephase`: `0.00 -> 0.05 -> 0.15`) leaves `expected_cut` unchanged (`1.8521`, ratio `0.9261`), while purity Tr(rho^2) drops from `1.0000` to `0.6082` and `0.2339` (off-diagonal Frobenius norm `0.9816 -> 0.4444`).
- **Harder ensembles expose the real baseline gap:** On `n=5` (6-graph quick scan), the greedy heuristic hits `1.000` mean ratio; on `n=6` (`edge_prob=0.65`, 10 graphs), greedy drops to `0.9232`, making the crossover gap measurable.
- **Noise widens the crossover gap at higher depth:** On `n=6`, QAOA (`COBYLA` multi-restart) stays below greedy across the tested noise sweep, with `crossover_gap_q_minus_g` widening from `-0.0331` to `-0.0595` (`p=2`) and from `-0.0291` to `-0.0721` (`p=3`) as `p_dephase` goes from `0.00` to `0.20`.
- **Physical invariants stay at machine precision:** Trace error stays around `~1e-16` to `~2e-15` across all scans.

## Visual Diagnostics

| `n=5` Scan (`crossover_summary.csv`) | `n=6` Scan (`crossover_summary_n6.csv`) |
| :---: | :---: |
| ![Noisy QAOA vs Greedy (n=5)](crossover_plot_n5.png) | ![Noisy QAOA vs Greedy (n=6)](crossover_plot_n6.png) |

## Results Summary (`n=6`, 10 graphs, `greedy_ratio_mean = 0.923214`)

| Depth `p` | `p_dephase` | QAOA Ratio Mean | 95% CI | Crossover Gap (`Q - G`) | Purity Tr(rho^2) | Max Trace Error |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2 | 0.00 | 0.890159 | 0.033994 | -0.033056 | 1.000000 | 1.11e-15 |
| 2 | 0.02 | 0.883591 | 0.034964 | -0.039624 | 0.628198 | 1.22e-15 |
| 2 | 0.05 | 0.877177 | 0.038296 | -0.046037 | 0.332936 | 8.88e-16 |
| 2 | 0.10 | 0.868702 | 0.039643 | -0.054512 | 0.140757 | 8.88e-16 |
| 2 | 0.20 | 0.863750 | 0.034349 | -0.059464 | 0.052665 | 8.88e-16 |
| 3 | 0.00 | 0.894103 | 0.036828 | -0.029112 | 1.000000 | 1.11e-15 |
| 3 | 0.02 | 0.890841 | 0.032748 | -0.032373 | 0.505716 | 1.78e-15 |
| 3 | 0.05 | 0.879159 | 0.035415 | -0.044056 | 0.217046 | 1.11e-15 |
| 3 | 0.10 | 0.868951 | 0.035142 | -0.054263 | 0.084137 | 8.88e-16 |
| 3 | 0.20 | 0.851120 | 0.035511 | -0.072094 | 0.039946 | 1.55e-15 |

## Repository Layout

```text
qaoa-noise-crossover/
├── src/
│   ├── graph_maxcut.py       # Graph generation, exact Max-Cut, greedy baseline
│   ├── qaoa_density.py       # Density-matrix QAOA (einsum mixer + Z-dephasing)
│   └── falsification.py      # Trace, Hermiticity, PSD & normalization checks
├── tests/
│   └── test_invariants.py    # Pytest checks for physical invariants & bounds
├── scripts/
│   ├── check_purity_p1.py    # Purity & coherence decay check at p=1
│   ├── run_scan.py           # Parameterized COBYLA scan (n=5)
│   ├── run_scan_n6.py        # Denser n=6 scan with purity tracking
│   └── plot_crossover.py     # Publication-style errorbar plots with 95% CI
├── crossover_summary.csv
├── crossover_summary_n6.csv
├── crossover_plot_n5.png
└── crossover_plot_n6.png
```

## Reproducibility

```bash
python -m pip install numpy scipy pandas matplotlib pytest
python -m pytest -q
python scripts/check_purity_p1.py
python scripts/run_scan_n6.py
python scripts/plot_crossover.py
```

## Scope & Limitations

- Small-ensemble exact simulation (`n=5`, `n=6`); results reflect single-qubit Z-dephasing rather than correlated readout or two-qubit depolarizing errors.
- Derivative-free `COBYLA` budgets (`maxiter` / restarts) trade wall-clock runtime against global angle optimality at higher depths.
