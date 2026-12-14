import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
import warnings
from functools import partial

from JAXDISORT.subroutines import (
    Gauss_Legendre_quad,
    _is_concrete,
    _safe_sqrt,
    _int_powers,
    _DTYPE,
    _SHORTCUT_THRESHOLD,
    _RESONANCE_THRESHOLD,
)


def _asso_leg_recurrence_coeffs(NFourier, NLeg):
    """Coefficients of the three-term recurrence of `_asso_leg_table_by_offset`,
    each of shape (NLeg, NFourier, 1), and its diagonal seed and first-step factors, each of shape (NFourier, 1).
    """
    ms_all = np.arange(NFourier)
    ells = ms_all[None, :] + np.arange(NLeg)[:, None]                                # Degree l = m + r; (NLeg, NFourier)
    with np.errstate(invalid="ignore", divide="ignore"):                             # Unused rows r < 2
        c1 = (2 * ells - 1) / np.sqrt((ells - ms_all) * (ells + ms_all))
        c2 = np.sqrt((ells - 1 - ms_all) * (ells - 1 + ms_all) / ((ells - ms_all) * (ells + ms_all)))
    # The rows r < 2 are seeds, and the degrees l >= NLeg are not part of the table and are left as zeros
    c1[:2] = c2[:2] = 0
    c1[ells >= NLeg] = 0
    c2[ells >= NLeg] = 0
    # Factors of the diagonal seeds, for all orders at once via a cumulative product over `m`
    diag_factors = np.cumprod(
        np.concatenate([[1.0], -np.sqrt((2 * ms_all[1:] - 1) / (2 * ms_all[1:]))])
    )
    # Factors of the first step of the recurrence
    first_step = np.sqrt(2 * ms_all + 1) * (ms_all + 1 < NLeg)
    return c1[:, :, None], c2[:, :, None], diag_factors[:, None], first_step[:, None]


def _asso_leg_table_by_offset(x, NFourier, NLeg):
    """Table of the normalized associated Legendre functions of section 3.3.2, with the Condon-Shortley phase
    like `scipy.special.lpmv`, for all orders m < NFourier and degrees l < NLeg, built in a single pass by their
    recurrences (a `lax.scan` over the degree, vectorized over the orders and `x`, which may be traced).

    Returns
    -------
    3darray of shape (NFourier, NLeg, x.size) whose entry [m, r, :] is the function of degree l = m + r
    (zero if m + r >= NLeg), so that `table[m, :NLeg - m, :]` holds all the degrees of order m.
    The functions of even r are even in `x` and those of odd r are odd.
    """
    x = jnp.asarray(x)  # Computed in the precision of `x`: double in the eigenproblems
    c1, c2, diag_factors, first_step = (jnp.asarray(c, x.dtype) for c in _asso_leg_recurrence_coeffs(NFourier, NLeg))
    # The powers of sqrt(1 - x^2) are taken such that their derivatives are finite at x = +-1
    table_0 = diag_factors * _int_powers(_safe_sqrt(1 - x**2), NFourier)               # (NFourier, Nx)
    if NLeg == 1:
        return table_0[:, None, :]
    table_1 = first_step * x[None, :] * table_0

    # March up in degree, vectorized over all orders simultaneously
    def step(carry, coeffs):
        table_rm2, table_rm1 = carry
        c1_r, c2_r = coeffs
        table_r = c1_r * x * table_rm1 - c2_r * table_rm2
        return (table_rm1, table_r), table_r

    _, table_rest = lax.scan(step, (table_0, table_1), (c1[2:], c2[2:]))             # (NLeg - 2, NFourier, Nx)
    table = jnp.concatenate([table_0[None], table_1[None], table_rest], axis=0)
    return jnp.transpose(table, (1, 0, 2))


def _solve_for_gen_and_part_sols(
    NFourier,                    # Number of intensity Fourier modes
    scaled_omega_arr,            # Delta-scaled single-scattering albedos
    N, NLeg,                     # Number of 1) upper hemisphere quadrature nodes; 2) phase function Legendre coefficients
    NLayers,                     # Number of layers
    weighted_scaled_Leg_coeffs,  # Weighted and delta-scaled Legendre coefficients
    mu0, I0_div_4pi,             # Primary properties of the direct beam
    there_is_beam_source,        # Is there a beam source?
    scaled_mu0_arr,              # Cosine of the direct beam in each delta-scaled layer
    there_is_iso_source,         # Is there an isotropic source?
):
    """
    Diagonalizes the coefficient matrix of the system of ordinary differential equations (ODEs)
    for each Fourier mode and returns the eigenpairs which give the general solution up to unknown coefficients.
    Also solves for the direct-beam particular solution to each system of ODEs and returns its coefficient vector.
    Returns `G_collect`, `K_collect`, `B_collect` (`None` without a beam source), `G_inv_collect_0`
    (`None` without an isotropic source), the associated Legendre table `asso_leg_table` and `omega_times_Leg`
    with the (mode, layer) pairs of the no-scattering shortcut zeroed.
    This function is wrapped by the `_assemble_intensity_and_fluxes` function.
    See PythonicDISORT's Jupyter Notebook (the Comprehensive Documentation), especially section 3, for documentation,
    explanation and derivation.
    The labels in this file reference labels in that notebook, especially sections 3 and 4.

    Unlike PythonicDISORT, the eigenproblem of each pair is symmetrized and solved through a Cholesky decomposition
    (Stamnes, Tsay & Nakajima 1988), see `_gen_and_part_sols_kernel`. The computation is the jitted kernel; this
    wrapper decides, where the inputs are not traced, which Fourier modes scatter at all, and issues the warnings.

    Arguments of _solve_for_gen_and_part_sols
    |            Variable            |            Type / Shape            |
    | ------------------------------ | ---------------------------------- |
    | `NFourier`                     | scalar                             |
    | `scaled_omega_arr`             | `NLayers`                          |
    | `N`                            | scalar                             |
    | `NLeg`                         | scalar                             |
    | `NLayers`                      | scalar                             |
    | `weighted_scaled_Leg_coeffs`   | `NLayers x NLeg`                   |
    | `mu0`                          | scalar                             |
    | `I0_div_4pi`                   | scalar                             |
    | `there_is_beam_source`         | boolean                            |
    | `scaled_mu0_arr`               | `NLayers` or `None`                |
    | `there_is_iso_source`          | boolean                            |
    """
    # The Fourier modes beyond the last one in which some layer scatters need no diagonalization
    # (the no-scattering shortcut of every pair); this is decided where the inputs are not traced
    if _is_concrete(scaled_omega_arr, weighted_scaled_Leg_coeffs):
        degrees = np.minimum(np.arange(NFourier)[:, None] + np.arange(NLeg)[None, :], NLeg - 1)
        omega_times_Leg = (np.asarray(scaled_omega_arr)[:, None] / 2) * np.asarray(weighted_scaled_Leg_coeffs)
        scatters = np.any(np.abs(omega_times_Leg[:, degrees]) > _SHORTCUT_THRESHOLD, axis=(0, 2))  # (NFourier,)
        NFourier_scat = int(np.flatnonzero(scatters)[-1]) + 1 if np.any(scatters) else 0
    else:
        NFourier_scat = NFourier

    outputs, diagnostics = _gen_and_part_sols_kernel(
        scaled_omega_arr, weighted_scaled_Leg_coeffs, mu0, I0_div_4pi, scaled_mu0_arr,
        NFourier=NFourier, NFourier_scat=NFourier_scat, N=N, NLeg=NLeg, NLayers=NLayers,
        there_is_beam_source=there_is_beam_source, there_is_iso_source=there_is_iso_source,
    )

    # Warnings, where the diagnostics are not traced. Note that Python prints each distinct warning only once per
    # process by default.
    if _is_concrete(diagnostics):
        if diagnostics["not_positive_definite"]:
            warnings.warn(
                "The coefficient matrices of some Fourier modes and layers cannot be symmetrized because the odd part"
                + " of their scattering is not positive definite (an unphysical truncated phase function), so their"
                + " eigenpairs and the outputs are NaN."
            )
        if diagnostics["nonpositive_K_squared"]:
            warnings.warn(
                "Some squared eigenvalues of the coefficient matrices are non-positive."
                + " Their square roots, and consequently some outputs, will be NaN."
            )
        if diagnostics["resonant_not_at_node"]:
            # Refer to section 3.5.1 of the Comprehensive Documentation
            warnings.warn(
                "`-1/mu0` is close to an eigenvalue so the results may be inaccurate."
                + " Consider slightly perturbing `mu0`."
            )
    return outputs


@partial(
    jax.jit,
    static_argnames=("NFourier", "NFourier_scat", "N", "NLeg", "NLayers", "there_is_beam_source", "there_is_iso_source"),
)
def _gen_and_part_sols_kernel(
    scaled_omega_arr, weighted_scaled_Leg_coeffs, mu0, I0_div_4pi, scaled_mu0_arr, *,
    NFourier, NFourier_scat, N, NLeg, NLayers, there_is_beam_source, there_is_iso_source,
):
    """The computation of `_solve_for_gen_and_part_sols`, for the Fourier modes below `NFourier_scat`; the modes
    from `NFourier_scat` on take the no-scattering shortcut. Returns its outputs and a dictionary of diagnostics.
    It computes in double precision, as Stamnes' DISORT does its eigenproblems and the particular solutions for the beam:
    in single precision the eigenvalues lose too much accuracy (refer to `docs/PORT_NOTES.md`). The outputs are in `_DTYPE`.

    Notable internal variables of _gen_and_part_sols_kernel
    |       Variable      |             Type / Shape               |
    | ------------------- | -------------------------------------- |
    | `G_collect`         | `NFourier x NLayers x NQuad x NQuad`   |
    | `K_collect`         | `NFourier x NLayers x NQuad`           |
    | `apb`               | `S x NLayers x NQuad/2 x NQuad/2`      | alpha + beta; S = `NFourier_scat`
    | `amb`               | `S x NLayers x NQuad/2 x NQuad/2`      | alpha - beta
    | `B_collect`         | `NFourier x NLayers x NQuad` or `None` |
    | `G_inv_collect_0`   | `NLayers x NQuad x NQuad` or `None`    |
    | `asso_leg_table`    | `NFourier x NLeg x (NQuad/2 or NQuad/2 + 1)` | Entry [m, r, :] has degree l = m + r; the last column is at `-mu0` (if there is a beam)
    | `omega_times_Leg`   | `NLayers x NFourier x NLeg`            | Scattering kernel coefficients; entry [l, m, r] has degree m + r
    """
    ############################### Assemble system and diagonalize coefficient matrix #########################################
    ########################### Refer to section 3.3.2 of the Comprehensive Documentation  #####################################
    NQuad = 2 * N
    S = NFourier_scat
    f64 = jnp.float64  # NumPy constants are also converted explicitly, else they are rounded to single precision
    scaled_omega_arr, weighted_scaled_Leg_coeffs, mu0, I0_div_4pi = (
        jnp.asarray(x, f64) for x in (scaled_omega_arr, weighted_scaled_Leg_coeffs, mu0, I0_div_4pi)
    )
    if there_is_beam_source:
        scaled_mu0_arr = jnp.asarray(scaled_mu0_arr, f64)
    mu_arr_pos, W = (jnp.asarray(x, f64) for x in Gauss_Legendre_quad(N))
    M_inv = 1 / mu_arr_pos

    # Initialization: every pair takes the no-scattering shortcut (trivial diagonalization) until it is overwritten
    # --------------------------------------------------------------------------------------------------------------------------
    G_trivial = np.zeros((NQuad, NQuad))
    G_trivial[:N, N:] = G_trivial[N:, :N] = np.eye(N)
    G_trivial = jnp.asarray(G_trivial, f64)
    K_trivial = jnp.concatenate([-M_inv, M_inv])
    G_collect = jnp.broadcast_to(G_trivial, (NFourier, NLayers, NQuad, NQuad))
    K_collect = jnp.broadcast_to(K_trivial, (NFourier, NLayers, NQuad))
    B_collect = jnp.zeros((NFourier, NLayers, NQuad), f64) if there_is_beam_source else None
    G_inv_collect_0 = jnp.broadcast_to(G_trivial, (NLayers, NQuad, NQuad)) if there_is_iso_source else None

    if there_is_beam_source:
        asso_leg_table = _asso_leg_table_by_offset(jnp.append(mu_arr_pos, -mu0), NFourier, NLeg)
    else:
        asso_leg_table = _asso_leg_table_by_offset(mu_arr_pos, NFourier, NLeg)
    # --------------------------------------------------------------------------------------------------------------------------

    # Row r of mode m has degree m + r. The degrees beyond NLeg - 1 are clamped to NLeg - 1;
    # their rows contribute nothing because the associated Legendre table vanishes there.
    ms = np.arange(NFourier)
    degrees = np.minimum(ms[:, None] + np.arange(NLeg)[None, :], NLeg - 1)                        # (NFourier, NLeg)
    omega_times_Leg = ((scaled_omega_arr[:, None] / 2) * weighted_scaled_Leg_coeffs)[:, degrees]  # (NLayers, NFourier, NLeg)
    no_shortcut = jnp.any(jnp.abs(omega_times_Leg) > _SHORTCUT_THRESHOLD, axis=2).T              # (NFourier, NLayers)

    diagnostics = dict(not_positive_definite=False, nonpositive_K_squared=False, resonant_not_at_node=False)
    if S > 0:
        ns = no_shortcut[:S]                                                                     # (S, NLayers)
        # Batched over the (mode, layer) pairs of the first S Fourier modes
        # --------------------------------------------------------------------------------------------------------------------------
        # alpha + beta and alpha - beta come from the even and the odd rows respectively, refer to the note for developers
        # in section 3.3.2.
        asso_leg_even = asso_leg_table[:S, 0::2, :N]                                             # (S, NLeg/2, N)
        asso_leg_odd = asso_leg_table[:S, 1::2, :N]
        omega_times_Leg_S = jnp.swapaxes(omega_times_Leg[:, :S, :], 0, 1)                        # (S, NLayers, NLeg)
        apb = ((2 * M_inv[:, None]) * (omega_times_Leg_S[:, :, None, 0::2] * jnp.swapaxes(asso_leg_even, 1, 2)[:, None])) @ (
            asso_leg_even * W
        )[:, None] - jnp.diag(M_inv)                                                             # (S, NLayers, N, N)
        amb = ((2 * M_inv[:, None]) * (omega_times_Leg_S[:, :, None, 1::2] * jnp.swapaxes(asso_leg_odd, 1, 2)[:, None])) @ (
            asso_leg_odd * W
        )[:, None] - jnp.diag(M_inv)
        # --------------------------------------------------------------------------------------------------------------------------

        # Diagonalization of coefficient matrix (refer to section 3.4 of the Comprehensive Documentation)
        # --------------------------------------------------------------------------------------------------------------------------
        # With t = sqrt(W mu), X_o = -diag(t) amb diag(1/t) and X_e = -diag(t) apb diag(1/t) are symmetric and
        # apb @ amb = diag(1/t) X_e X_o diag(t). X_o is positive definite for physical phase functions, so with its
        # Cholesky decomposition X_o = L L^T the eigenpairs of apb @ amb are those of the symmetric L^T X_e L:
        # eigenvalues K^2 and eigenvectors diag(1/t) L^-T V (Stamnes, Tsay & Nakajima 1988, JQSRT 39, 415).
        t = jnp.sqrt(W * mu_arr_pos)
        scaling = -t[:, None] / t[None, :]
        X_o = scaling * amb
        X_e = scaling * apb
        X_o = (X_o + jnp.swapaxes(X_o, -1, -2)) / 2
        L = lax.linalg.cholesky(X_o, symmetrize_input=False)                                     # NaN if not positive definite
        eigenvecs_V, K_squared_arr = lax.linalg.eigh(
            jnp.swapaxes(L, -1, -2) @ X_e @ L, sort_eigenvalues=False
        )
        L_inv_T_V = lax.linalg.triangular_solve(L, eigenvecs_V, left_side=True, lower=True, transpose_a=True)
        eigenvecs_GmG_unnormalized = L_inv_T_V / t[:, None]
        # Unit eigenvectors, as from `numpy.linalg.eig`
        eigenvecs_GmG_arr = eigenvecs_GmG_unnormalized / jnp.linalg.norm(eigenvecs_GmG_unnormalized, axis=-2, keepdims=True)
        diagnostics["not_positive_definite"] = jnp.any(ns & jnp.any(jnp.isnan(L), axis=(-2, -1)))
        diagnostics["nonpositive_K_squared"] = jnp.any(ns[:, :, None] & (K_squared_arr <= 0))

        # Eigenvalues arranged negative then positive
        K_arr_pos = jnp.sqrt(K_squared_arr)
        K_arr = jnp.concatenate((-K_arr_pos, K_arr_pos), axis=-1)

        # Build eigenvector matrix from four blocks
        eigenvecs_GmG_arr = eigenvecs_GmG_arr / 2
        eigenvecs_GpG_arr = amb @ (eigenvecs_GmG_arr / K_arr_pos[:, :, None, :])
        GpG_p_GmG_div_2 = eigenvecs_GpG_arr + eigenvecs_GmG_arr
        GpG_m_GmG_div_2 = eigenvecs_GpG_arr - eigenvecs_GmG_arr
        G_scat = jnp.concatenate(
            [
                jnp.concatenate([GpG_p_GmG_div_2, GpG_m_GmG_div_2], axis=-1),
                jnp.concatenate([GpG_m_GmG_div_2, GpG_p_GmG_div_2], axis=-1),
            ],
            axis=-2,
        )                                                                                        # (S, NLayers, NQuad, NQuad)
        G_collect = G_collect.at[:S].set(jnp.where(ns[:, :, None, None], G_scat, G_trivial))
        K_collect = K_collect.at[:S].set(jnp.where(ns[:, :, None], K_arr, K_trivial))
        if there_is_iso_source:
            G_inv_collect_0 = jnp.where(ns[0][:, None, None], jnp.linalg.inv(G_scat[0]), G_trivial)
        # --------------------------------------------------------------------------------------------------------------------------

        if there_is_beam_source:
            # The direct beam decays at the rate 1/mu0 in the layer of each (mode, layer) pair
            inv_mu0_arr = (1 / scaled_mu0_arr)[None, :, None]                                    # (1, NLayers, 1)
            # The positive eigenvalues which equal 1/mu0 to within the threshold; their pairs are resonant
            resonant_K = ns[:, :, None] & (jnp.abs(K_arr_pos - inv_mu0_arr) < _RESONANCE_THRESHOLD)
            resonant = jnp.any(resonant_K, axis=-1)                                              # (S, NLayers)

            # Warn if -1/mu0 is close to an eigenvalue (see section 3.5.1 of the Comprehensive Documentation)
            at_node = jnp.any(jnp.abs(M_inv - inv_mu0_arr) < _RESONANCE_THRESHOLD, axis=-1)      # (1, NLayers)
            diagnostics["resonant_not_at_node"] = jnp.any(resonant & ~at_node)

            # Solve for particular solution w.r.t. direct beam source (refer to section 3.5.1 of the Comprehensive Documentation)
            # --------------------------------------------------------------------------------------------------------------------------
            X_temp = (
                (2 * I0_div_4pi) * (2 - (np.arange(S) == 0))[:, None, None] * asso_leg_table[:S, None, :, N] * omega_times_Leg_S
            )                                                                                    # (S, NLayers, NLeg)
            # The sum of the upward and downward halves of the source vector and their difference (downward minus upward);
            # the minus sign of the source is absorbed into them
            X_sum = 2 * M_inv * jnp.einsum("slr, srn -> sln", X_temp[:, :, 1::2], asso_leg_odd)
            X_diff = -2 * M_inv * jnp.einsum("slr, srn -> sln", X_temp[:, :, 0::2], asso_leg_even)

            # The reduction of order of section 3.5.1, with q = B_neg - B_pos and p = B_pos + B_neg.
            LHS_arr = inv_mu0_arr[..., None] ** 2 * np.eye(N) - apb @ amb                        # (S, NLayers, N, N)
            RHS_arr = inv_mu0_arr * X_diff - (apb @ X_sum[..., None])[..., 0]                    # (S, NLayers, N)
            # If -1/mu0 equals an eigenvalue to rounding, e.g. when `mu0` is a quadrature node which a high Fourier mode
            # barely scatters into or out of, the matrix is singular to working precision. The resonant pairs are solved
            # instead in the eigenbasis of apb @ amb = Q diag(K^2) Q^-1, with Q = diag(1/t) L^-T V and Q^-1 = V^T L^T diag(t),
            # dropping the resonant eigen-directions (a pseudoinverse); their matrices are replaced by the identity in the
            # regular solve so that it is finite, as are its derivatives.
            q_regular = jnp.linalg.solve(
                jnp.where(resonant[..., None, None], np.eye(N), LHS_arr), RHS_arr[..., None]
            )[..., 0]
            inv_mu0_sq_m_K_sq = inv_mu0_arr**2 - K_squared_arr
            d = jnp.where(resonant_K, 0, 1 / jnp.where(resonant_K, 1, inv_mu0_sq_m_K_sq))         # (S, NLayers, N)
            in_eigenbasis = jnp.swapaxes(eigenvecs_V, -1, -2) @ (jnp.swapaxes(L, -1, -2) @ (t * RHS_arr)[..., None])
            q_resonant = (eigenvecs_GmG_unnormalized @ (d[..., None] * in_eigenbasis))[..., 0]
            q = jnp.where(resonant[..., None], q_resonant, q_regular)
            p = (X_sum - (amb @ q[..., None])[..., 0]) / inv_mu0_arr
            B_scat = jnp.concatenate([(p - q) / 2, (p + q) / 2], axis=-1)                        # (S, NLayers, NQuad)
            B_collect = B_collect.at[:S].set(jnp.where(ns[:, :, None], B_scat, 0))
            # --------------------------------------------------------------------------------------------------------------------------

    outputs = (
        G_collect,
        K_collect,
        B_collect,
        G_inv_collect_0,
        asso_leg_table,
        omega_times_Leg * no_shortcut.T[:, :, None],
    )
    return jax.tree_util.tree_map(lambda x: x.astype(_DTYPE), outputs), diagnostics
