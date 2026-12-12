import numpy as np
import scipy as sc
import jax.numpy as jnp
import JAXDISORT  # noqa: F401  (enables float64)
from JAXDISORT.subroutines import Gauss_Legendre_quad, compute_BDRF_Fourier_modes, to_diag_ordered_form
from JAXDISORT._solve_for_gen_and_part_sols import _solve_for_gen_and_part_sols
from JAXDISORT._solve_for_coeffs import _assemble_blocks, _block_tridiagonal_solve, _dense_LHS
from math import pi
import pytest

# ======================================================================================================
# Test Problem JAX banded solver: block Thomas (JAXDISORT's banded solve) against LAPACK
# ======================================================================================================
# JAXDISORT solves the boundary-condition system of NLayers >= `use_banded_solver_NLayers` layers by block Thomas,
# without pivoting between block rows, where PythonicDISORT calls LAPACK's banded LU with partial pivoting (`dgbsv`).
# On DISORT systems with thin to thick layers, many layers, nearly conservative scattering and a reflecting surface,
# its normwise backward error must be at most 10 machine epsilons, or 10 times that of `dgbsv` (it is backward stable),
# and its error against the solution refined in extended precision at most 1e-10. In the Fourier mode 0 of nearly
# conservative scattering it is up to about 100 times less accurate than `dgbsv` (2026-12-12: at worst 8e-13 against
# 3e-13), which was accepted over iterative refinement and over a pivoted block LU since such errors are far below
# what radiances need (intensity errors must stay well below 1%).

EPS = np.finfo(float).eps
mu0 = 0.6


def Hapke(mu, neg_mup, dphi):
    cos_alpha = (mu * neg_mup - np.sqrt(1 - mu**2) * np.sqrt(1 - neg_mup**2) * np.cos(dphi)).clip(min=-1, max=1)
    B = 0.06 / (0.06 + np.tan(np.arccos(cos_alpha) / 2))
    H0 = (1 + 2 * neg_mup) / (1 + 2 * neg_mup * np.sqrt(0.4))
    H = (1 + 2 * mu) / (1 + 2 * mu * np.sqrt(0.4))
    return 0.6 / 4 / (mu + neg_mup) * ((1 + B) * (1 + cos_alpha / 2) + H0 * H - 1)


def disort_blocks(NLayers, NQuad, thickness_range, omega_max, BDRF, g_range=(0.6, 0.9), NFourier=3, seed=0):
    """The blocks and RHS of the boundary-condition system of a random atmosphere with a direct beam, for each of
    the first `NFourier` Fourier modes; half of the layers have the single-scattering albedo `omega_max`."""
    rng = np.random.default_rng(seed)
    N = NQuad // 2
    tau_arr = np.cumsum(10 ** rng.uniform(*np.log10(thickness_range), NLayers))
    omega_arr = np.where(rng.uniform(size=NLayers) < 0.5, omega_max, rng.uniform(0.5, omega_max, NLayers))
    g = rng.uniform(*g_range, NLayers)
    weighted_Leg_coeffs = g[:, None] ** np.arange(NQuad) * (2 * np.arange(NQuad) + 1)
    G, K, B, _, _, _ = _solve_for_gen_and_part_sols(
        NFourier, omega_arr, N, NQuad, NQuad, NLayers, weighted_Leg_coeffs, mu0, 1 / (4 * pi), True,
        np.full(NLayers, mu0), False,
    )
    mu_arr_pos = Gauss_Legendre_quad(N)[0]
    NBDRF = NFourier if callable(BDRF) else len(BDRF)
    tau_arr_with_0 = np.concatenate([[0], tau_arr])
    beam_arr_with_0 = np.exp(-tau_arr_with_0 / mu0)
    return _assemble_blocks(
        G, K, B, None, tau_arr_with_0,
        compute_BDRF_Fourier_modes(BDRF, mu_arr_pos, mu_arr_pos, min(NFourier, NBDRF)),
        compute_BDRF_Fourier_modes(BDRF, mu_arr_pos, np.array([mu0]), NBDRF),
        mu0 / pi * beam_arr_with_0[-1], beam_arr_with_0, jnp.zeros((NFourier, N)), jnp.zeros((NFourier, N)),
        NFourier=NFourier, N=N, Nscoeffs=0, NLayers=NLayers, NBDRF=NBDRF,
    )


cases = {  # NLayers, NQuad, range of the layer thicknesses, largest single-scattering albedo, BDRF (and range of g)
    "thin": (64, 16, (1e-6, 1e-3), 0.99, [0.3]),
    "thick": (64, 16, (1e2, 1e3), 1 - 1e-6, [1.0]),
    "mixed": (256, 16, (1e-6, 1e3), 1 - 1e-6, [1.0]),
    "many layers": (1024, 4, (1e-6, 1e3), 1 - 1e-6, [1.0], (0.3, 0.6)),  # 4 streams cannot take g up to 0.9
    "NQuad 48": (64, 48, (1e-3, 1e1), 1 - 1e-6, [0.06]),
    "NQuad 64": (16, 64, (1e-6, 1e3), 1 - 1e-6, [1.0]),
    "Hapke BDRF": (32, 16, (1e-6, 1e3), 1 - 1e-6, Hapke),
}


def refine(A, b, x, steps=3):
    """`x` iteratively refined with residuals in extended precision (long double)."""
    A_ld, b_ld, x_ld = A.astype(np.longdouble), b.astype(np.longdouble), x.astype(np.longdouble)
    LU = sc.linalg.lu_factor(A)
    for _ in range(steps):
        x_ld = x_ld + sc.linalg.lu_solve(LU, (b_ld - A_ld @ x_ld).astype(float)).astype(np.longdouble)
    return x_ld


@pytest.mark.parametrize("case", cases)
def test_block_Thomas(case):
    print()
    D, A_upper, C_lower, RHS = disort_blocks(*cases[case])
    N = A_upper.shape[-2]
    rng = np.random.default_rng(1)
    LHS = np.asarray(_dense_LHS(D, A_upper, C_lower))
    for RHS_kind, RHS_test in (("beam", RHS), ("random", jnp.asarray(rng.normal(size=RHS.shape)))):
        x_Thomas = np.moveaxis(np.asarray(_block_tridiagonal_solve(  # Layers first
            *(jnp.moveaxis(X, -3, 0) for X in (D, A_upper, C_lower)), jnp.moveaxis(RHS_test, -2, 0)
        )), 0, -2).reshape(RHS.shape[0], -1)
        b = np.asarray(RHS_test).reshape(RHS.shape[0], -1)
        for m in range(LHS.shape[0]):
            x_dense = np.linalg.solve(LHS[m], b[m])
            x_dgbsv = sc.linalg.solve_banded((3 * N - 1, 3 * N - 1), to_diag_ordered_form(LHS[m], 3 * N - 1, 3 * N - 1), b[m])
            norm_A = np.max(np.sum(np.abs(LHS[m]), axis=1))

            def backward_error(x):
                return np.max(np.abs(LHS[m] @ x - b[m])) / (norm_A * np.max(np.abs(x)) + np.max(np.abs(b[m])))

            x_refined = refine(LHS[m], b[m], x_dense)

            def forward_error(x):
                return float(np.max(np.abs(x.astype(np.longdouble) - x_refined)) / np.max(np.abs(x_refined)))

            eta, eta_dgbsv = backward_error(x_Thomas[m]), backward_error(x_dgbsv)
            err, err_dgbsv = forward_error(x_Thomas[m]), forward_error(x_dgbsv)
            print(f"{case}, {RHS_kind} RHS, mode {m}: backward error {eta:.1e} (dgbsv {eta_dgbsv:.1e}),"
                  + f" error {err:.1e} (dgbsv {err_dgbsv:.1e})")
            assert eta <= max(10 * EPS, 10 * eta_dgbsv)
            assert err <= 1e-10
