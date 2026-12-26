import numpy as np


def density_matrix_diagnostics(rho: np.ndarray, tol: float = 1e-9) -> dict[str, float | bool]:
    trace_val = float(np.real(np.trace(rho)))
    herm_err = float(np.max(np.abs(rho - rho.conj().T)))
    eigvals = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    min_eig = float(np.min(eigvals))
    return {
        "trace": trace_val,
        "trace_ok": abs(trace_val - 1.0) < tol,
        "herm_err": herm_err,
        "herm_ok": herm_err < tol,
        "min_eig": min_eig,
        "psd_ok": min_eig >= -tol,
    }


def check_noise_inflation_artifact(
    expected_cut: float,
    raw_diag_sum_bug: float,
) -> dict[str, float]:
    """Detects unnormalized/non-trace-preserving readout bugs."""
    return {
        "expected_cut": expected_cut,
        "bug_cut": raw_diag_sum_bug,
        "relative_distortion": abs(raw_diag_sum_bug - expected_cut) / max(abs(expected_cut), 1e-12),
    }