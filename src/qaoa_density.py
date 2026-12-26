import numpy as np


def _z_diagonal(n_nodes: int, qubit: int) -> np.ndarray:
    dim = 1 << n_nodes
    idx = np.arange(dim)
    bits = (idx >> qubit) & 1
    return np.where(bits == 0, 1.0, -1.0).astype(np.float64)


def maxcut_cost_diagonal(n_nodes: int, edges: list[tuple[int, int, float]]) -> np.ndarray:
    """Eigenvalues of Max-Cut cost: sum_e w_e * (bits_u != bits_v)."""
    dim = 1 << n_nodes
    cost = np.zeros(dim, dtype=np.float64)
    idx = np.arange(dim)
    for u, v, w in edges:
        same = ((idx >> u) & 1) == ((idx >> v) & 1)
        cost += w * np.where(same, 0.0, 1.0)
    return cost


def apply_phase_separator(rho: np.ndarray, cost_diag: np.ndarray, gamma: float) -> np.ndarray:
    phase = np.exp(-1j * gamma * cost_diag)
    return (phase[:, None] * rho) * np.conj(phase)[None, :]


def apply_x_mixer(rho: np.ndarray, n_nodes: int, beta: float) -> np.ndarray:
    c = np.cos(beta)
    s = -1j * np.sin(beta)
    x_1q = np.array([[c, s], [s, c]], dtype=np.complex128)
    dim = 1 << n_nodes
    out = rho.reshape((2,) * n_nodes + (2,) * n_nodes)

    for q in range(n_nodes):
        # Left multiplication: U_q @ rho
        left_subscripts = list(range(n_nodes)) + [n_nodes + k for k in range(n_nodes)]
        u_subscripts = [2 * n_nodes, q]
        res_subscripts = list(left_subscripts)
        res_subscripts[q] = 2 * n_nodes
        out = np.einsum(
            out,
            left_subscripts,
            x_1q,
            u_subscripts,
            res_subscripts,
            optimize=True,
        )

        # Right multiplication: (U_q @ rho) @ U_q^\dagger
        u_dag = x_1q.conj().T
        right_subscripts = list(range(n_nodes)) + [n_nodes + k for k in range(n_nodes)]
        udag_subscripts = [n_nodes + q, 2 * n_nodes]
        res_right = list(right_subscripts)
        res_right[n_nodes + q] = 2 * n_nodes
        out = np.einsum(
            out,
            right_subscripts,
            u_dag,
            udag_subscripts,
            res_right,
            optimize=True,
        )

    return out.reshape((dim, dim))


def apply_dephasing_channel(rho: np.ndarray, n_nodes: int, p_dephase: float) -> np.ndarray:
    """Single-qubit phase-flip channel: (1 - p) rho + p Z_q rho Z_q."""
    if p_dephase <= 0.0:
        return rho
    out = rho
    for q in range(n_nodes):
        z_diag = _z_diagonal(n_nodes, q)
        z_rho_z = (z_diag[:, None] * out) * z_diag[None, :]
        out = (1.0 - p_dephase) * out + p_dephase * z_rho_z
    return out


def run_qaoa_noisy(
    n_nodes: int,
    edges: list[tuple[int, int, float]],
    gammas: np.ndarray,
    betas: np.ndarray,
    p_dephase: float = 0.0,
) -> tuple[float, np.ndarray]:
    dim = 1 << n_nodes
    psi0 = np.ones(dim, dtype=np.complex128) / np.sqrt(dim)
    rho = np.outer(psi0, np.conj(psi0))
    cost_diag = maxcut_cost_diagonal(n_nodes, edges)

    for g, b in zip(gammas, betas):
        rho = apply_phase_separator(rho, cost_diag, float(g))
        rho = apply_x_mixer(rho, n_nodes, float(b))
        rho = apply_dephasing_channel(rho, n_nodes, p_dephase)

    expected_cut = float(np.real(np.sum(cost_diag * np.real(np.diag(rho)))))
    return expected_cut, rho