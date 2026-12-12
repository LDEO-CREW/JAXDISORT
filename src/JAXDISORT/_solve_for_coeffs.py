from JAXDISORT.subroutines import Gauss_Legendre_quad, _poly_tau_derivative, _is_concrete

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
from functools import partial


def _solve_for_coeffs(
    NFourier,                                 # Number of intensity Fourier modes
    G_collect,                                # Eigenvector matrices
    K_collect,                                # Eigenvalues
    B_collect,                                # Coefficients vectors for particular solutions
    mathscr_v_coeffs,                         # Polynomial coefficients of the particular solution for isotropic internal sources
    scaled_tau_arr_with_0,                    # Delta-scaled lower boundary of layers with 0 inserted in front
    N, Nscoeffs,                              # Number of 1) upper hemisphere quadrature nodes; 2) isotropic source coefficients
    NLayers, NBDRF,                           # Number of 1) layers; 2) BDRF Fourier modes
    BDRF_at_nodes,                            # BDRF Fourier modes at the quadrature nodes
    BDRF_at_mu0,                              # BDRF Fourier modes at the upward quadrature nodes and `mu0`
    reflected_beam,                           # The direct beam which the BDRF reflects, without the BDRF
    beam_arr_with_0,                          # Transmittance of the direct beam at each delta-scaled layer boundary
    b_pos_at_nodes, b_neg_at_nodes,           # Fourier modes of the Dirichlet BCs at the quadrature nodes
    use_banded_solver_NLayers,                # Number of layers above or equal which to use the banded solver
):
    """
    Uses the boundary conditions to solve for the unknown coefficients
    of the general solution to the system of ordinary differential equations for each Fourier mode.
    Returns the coefficients.
    This function is wrapped by the `_assemble_intensity_and_fluxes` function.
    See the Jupyter Notebook, especially section 3, for documentation, explanation and derivation.
    The labels in this file reference labels in the Jupyter Notebook, especially sections 3 and 4.
    The computation is the jitted `_coeffs_kernel`; this wrapper raises `numpy.linalg.LinAlgError` where the inputs are
    not traced and the system is singular, as PythonicDISORT does. Whether there is a beam or an isotropic source
    is read from whether `B_collect` and `mathscr_v_coeffs` are `None`.

    Arguments of _solve_for_coeffs
    |            Variable            |                  Type / Shape                |
    | ------------------------------ | -------------------------------------------- |
    | `NFourier`                     | scalar                                       |
    | `G_collect`                    | `NFourier x NLayers x NQuad x NQuad`         |
    | `K_collect`                    | `NFourier x NLayers x NQuad`                 |
    | `B_collect`                    | `NFourier x NLayers x NQuad` or `None`       |
    | `mathscr_v_coeffs`             | `NLayers x NQuad x Nscoeffs` or `None`       |
    | `scaled_tau_arr_with_0`        | `NLayers + 1`                                |
    | `N`                            | scalar                                       |
    | `Nscoeffs`                     | scalar                                       |
    | `NLayers`                      | scalar                                       |
    | `NBDRF`                        | scalar                                       |
    | `BDRF_at_nodes`                | `min(NFourier, NBDRF) x NQuad/2 x NQuad/2`   |
    | `BDRF_at_mu0`                  | `NBDRF x NQuad/2 x 1` or `None`              |
    | `reflected_beam`               | scalar or `None`                             |
    | `beam_arr_with_0`              | `NLayers + 1` or `None`                      |
    | `b_pos_at_nodes`               | `NFourier x NQuad/2`                         |
    | `b_neg_at_nodes`               | `NFourier x NQuad/2`                         |
    | `use_banded_solver_NLayers`    | scalar                                       |
    """
    C_collect, singular = _coeffs_kernel(
        G_collect, K_collect, B_collect, mathscr_v_coeffs, scaled_tau_arr_with_0, BDRF_at_nodes, BDRF_at_mu0,
        reflected_beam, beam_arr_with_0, b_pos_at_nodes, b_neg_at_nodes,
        NFourier=NFourier, N=N, Nscoeffs=Nscoeffs, NLayers=NLayers, NBDRF=NBDRF,
        use_banded_solver=(NLayers >= use_banded_solver_NLayers),
    )
    if _is_concrete(singular) and singular:
        raise np.linalg.LinAlgError("Singular matrix")  # As `np.linalg.solve` raises on the dense path
    return C_collect


@partial(jax.jit, static_argnames=("NFourier", "N", "Nscoeffs", "NLayers", "NBDRF", "use_banded_solver"))
def _coeffs_kernel(
    G_collect, K_collect, B_collect, mathscr_v_coeffs, scaled_tau_arr_with_0, BDRF_at_nodes, BDRF_at_mu0,
    reflected_beam, beam_arr_with_0, b_pos_at_nodes, b_neg_at_nodes, *,
    NFourier, N, Nscoeffs, NLayers, NBDRF, use_banded_solver,
):
    """The computation of `_solve_for_coeffs`, batched over the Fourier modes. Also returns whether the system is
    singular: non-finite coefficients from finite eigenpairs.

    The rows of the LHS, i.e. of the boundary and continuity conditions, are those of PythonicDISORT, in its order:
    the top BC, the continuity of the upward then the downward intensity at each interface between layers, and
    the bottom BC. Partitioned into NQuad x NQuad blocks (columns: the coefficients of a layer), the LHS is block
    tridiagonal: row block r holds the downward intensity at the top of layer r and the upward intensity at its bottom,
    i.e. the intensities incident on layer r. Its subdiagonal block `A_r` is nonzero only in its upper half and its
    superdiagonal block `C_r` only in its lower half. Below `use_banded_solver_NLayers` layers the blocks are assembled
    into a dense LHS, as in PythonicDISORT; at or above it they are solved by block Thomas (`_block_tridiagonal_solve`).

    Notable internal variables of _coeffs_kernel
    |      Variable       |             Shape            |
    | ------------------- | ---------------------------- |
    | `C_collect`         | `NFourier x NLayers x NQuad` |
    | `D`                 | `NFourier x NLayers x NQuad x NQuad`     | Diagonal blocks
    | `A_upper`           | `NFourier x NLayers-1 x NQuad/2 x NQuad` | Upper half of the subdiagonal blocks of row blocks 1 to NLayers - 1
    | `C_lower`           | `NFourier x NLayers-1 x NQuad/2 x NQuad` | Lower half of the superdiagonal blocks of row blocks 0 to NLayers - 2
    | `RHS`               | `NFourier x NLayers x NQuad` |
    | `mathscr_v_top`     | `NLayers x NQuad`            | Particular solution for isotropic internal sources at the top of each layer
    | `mathscr_v_bottom`  | `NLayers x NQuad`            | Same but at the bottom of each layer
    """
    D, A_upper, C_lower, RHS = _assemble_blocks(
        G_collect, K_collect, B_collect, mathscr_v_coeffs, scaled_tau_arr_with_0, BDRF_at_nodes, BDRF_at_mu0,
        reflected_beam, beam_arr_with_0, b_pos_at_nodes, b_neg_at_nodes,
        NFourier=NFourier, N=N, Nscoeffs=Nscoeffs, NLayers=NLayers, NBDRF=NBDRF,
    )
    if use_banded_solver:
        # Layers first, to scan over them
        C_collect = jnp.moveaxis(_block_tridiagonal_solve(
            *(jnp.moveaxis(X, -3, 0) for X in (D, A_upper, C_lower)), jnp.moveaxis(RHS, -2, 0)
        ), 0, -2)
    else:
        # Dense LHS assembled from the blocks, one batched solve for all Fourier modes
        C_collect = jnp.linalg.solve(_dense_LHS(D, A_upper, C_lower), RHS.reshape(NFourier, -1, 1)).reshape(RHS.shape)
    singular = ~jnp.all(jnp.isfinite(C_collect)) & jnp.all(jnp.isfinite(G_collect)) & jnp.all(jnp.isfinite(K_collect))
    return C_collect, singular


def _assemble_blocks(
    G_collect, K_collect, B_collect, mathscr_v_coeffs, scaled_tau_arr_with_0, BDRF_at_nodes, BDRF_at_mu0,
    reflected_beam, beam_arr_with_0, b_pos_at_nodes, b_neg_at_nodes, *, NFourier, N, Nscoeffs, NLayers, NBDRF,
):
    """The blocks `D`, `A_upper` and `C_lower` of the LHS and the RHS of `_coeffs_kernel`, in its notation."""
    ################################## Solve for coefficients of homogeneous solution ##########################################
    ############# Refer to section 3.5.2 (single-layer) and 4 (multi-layer) of the Comprehensive Documentation #################
    there_is_beam_source = B_collect is not None
    there_is_iso_source = mathscr_v_coeffs is not None
    NQuad = 2 * N
    mu_arr_pos, W = Gauss_Legendre_quad(N)
    mu_arr_pos_times_W = mu_arr_pos * W
    thickness = scaled_tau_arr_with_0[1:] - scaled_tau_arr_with_0[:-1]                         # (NLayers,)

    # Generate mathscr_D (BDRF term) for every Fourier mode; the modes without one have R = 0, which gives the same rows
    # Just for this part, refer to section 3.3.2 of the Comprehensive Documentation
    # --------------------------------------------------------------------------------------------------------------------------
    NBDRF_solved = min(NFourier, NBDRF)
    R = jnp.zeros((NFourier, N, N))
    if NBDRF_solved > 0:
        mathscr_D_neg = (1 + (np.arange(NBDRF_solved) == 0))[:, None, None] * BDRF_at_nodes
        R = R.at[:NBDRF_solved].set(mathscr_D_neg * mu_arr_pos_times_W[None, None, :])
    # --------------------------------------------------------------------------------------------------------------------------

    # Assemble RHS
    # --------------------------------------------------------------------------------------------------------------------------
    # Top Dirichlet BC
    RHS_top = b_neg_at_nodes                                                                     # (NFourier, N)
    # Bottom Dirichlet BC
    RHS_bottom = b_pos_at_nodes
    # The interlayer rows
    RHS_middle = jnp.zeros((NFourier, NLayers - 1, NQuad))

    if there_is_iso_source:
        mathscr_v_top = _poly_tau_derivative(Nscoeffs, mathscr_v_coeffs, scaled_tau_arr_with_0[:-1], 0)
        mathscr_v_bottom = _poly_tau_derivative(Nscoeffs, mathscr_v_coeffs, scaled_tau_arr_with_0[1:], 0)
        # Top boundary
        RHS_top = RHS_top.at[0].add(-mathscr_v_top[0, N:])
        RHS_middle = RHS_middle.at[0].add(mathscr_v_top[1:, :] - mathscr_v_bottom[:-1, :])
        # Bottom boundary
        RHS_bottom = RHS_bottom.at[0].add(-mathscr_v_bottom[-1, :N])
        if NBDRF_solved > 0:
            RHS_bottom = RHS_bottom.at[0].add(R[0] @ mathscr_v_bottom[-1, N:])

    if there_is_beam_source:
        # Top boundary
        RHS_top = RHS_top - B_collect[:, 0, N:]
        RHS_middle = RHS_middle + (B_collect[:, 1:, :] - B_collect[:, :-1, :]) * beam_arr_with_0[1:-1, None]
        # Bottom boundary; `reflected_beam` times the BDRF is `mathscr_X_pos` times the transmittance of the beam
        BDRF_at_mu0_solved = jnp.zeros((NFourier, N))
        if NBDRF_solved > 0:
            BDRF_at_mu0_solved = BDRF_at_mu0_solved.at[:NBDRF_solved].set(BDRF_at_mu0[:NBDRF_solved, :, 0])
        RHS_bottom = RHS_bottom + reflected_beam * BDRF_at_mu0_solved + (
            (R @ B_collect[:, -1, N:, None])[:, :, 0] - B_collect[:, -1, :N]
        ) * beam_arr_with_0[-1]

    RHS = jnp.concatenate(
        [RHS_top, RHS_middle.reshape(NFourier, -1), RHS_bottom], axis=1
    ).reshape(NFourier, NLayers, NQuad)
    # --------------------------------------------------------------------------------------------------------------------------

    # Assemble the blocks of the LHS (the old version of this code is replicated in section 4 of the Comprehensive Documentation)
    # --------------------------------------------------------------------------------------------------------------------------
    # Per-layer thickness exponentials; the negative eigenvalues are the negated positive ones, so these are also the
    # exponentials of the former.
    E = jnp.exp(-thickness[None, :, None] * K_collect[:, :, N:])[:, :, None, :]                # (NFourier, NLayers, 1, N)
    G_up_neg, G_up_pos = G_collect[:, :, :N, :N], G_collect[:, :, :N, N:]                      # Upward intensity rows
    G_down_neg, G_down_pos = G_collect[:, :, N:, :N], G_collect[:, :, N:, N:]                  # Downward intensity rows

    # Upper half of the diagonal blocks: the top BC for layer 0, else the continuity of the downward intensity at the
    # top of the layer (the layer below the interface)
    sign = np.where(np.arange(NLayers) == 0, 1.0, -1.0)[None, :, None, None]
    D_upper = sign * jnp.concatenate([G_down_neg, G_down_pos * E], axis=-1)
    # Lower half: the continuity of the upward intensity at the bottom of the layer (the layer above the interface),
    # else the bottom BC for the last layer
    D_lower = jnp.concatenate([G_up_neg * E, G_up_pos], axis=-1)
    G_L = G_collect[:, -1]
    D_lower_last = jnp.concatenate(
        [(G_L[:, :N, :N] - R @ G_L[:, N:, :N]) * E[:, -1], G_L[:, :N, N:] - R @ G_L[:, N:, N:]], axis=-1
    )
    D_lower = D_lower.at[:, -1].set(D_lower_last)
    D = jnp.concatenate([D_upper, D_lower], axis=-2)                                           # (NFourier, NLayers, NQuad, NQuad)
    # The other layer at each interface
    A_upper = jnp.concatenate([G_down_neg[:, :-1] * E[:, :-1], G_down_pos[:, :-1]], axis=-1)  # Layer above, for row blocks 1, ...
    C_lower = -jnp.concatenate([G_up_neg[:, 1:], G_up_pos[:, 1:] * E[:, 1:]], axis=-1)        # Layer below, for row blocks ..., NLayers - 2
    # --------------------------------------------------------------------------------------------------------------------------

    return D, A_upper, C_lower, RHS


def _dense_LHS(D, A_upper, C_lower):
    """The dense LHS, of shape `... x L*NQuad x L*NQuad`, of the blocks of `_block_tridiagonal_solve` (same arguments)."""
    *batch, NLayers, NQuad, _ = D.shape
    zeros = jnp.zeros((*batch, NLayers - 1, NQuad // 2, NQuad))
    A_full = jnp.concatenate(
        [jnp.zeros((*batch, 1, NQuad, NQuad)), jnp.concatenate([A_upper, zeros], axis=-2)], axis=-3
    )                                                                                          # Block row 0 has none
    C_full = jnp.concatenate(
        [jnp.concatenate([zeros, C_lower], axis=-2), jnp.zeros((*batch, 1, NQuad, NQuad))], axis=-3
    )                                                                                          # The last block row has none
    LHS = (
        jnp.einsum("rs, ...rij -> ...risj", np.eye(NLayers), D)
        + jnp.einsum("rs, ...rij -> ...risj", np.eye(NLayers, k=-1), A_full)
        + jnp.einsum("rs, ...rij -> ...risj", np.eye(NLayers, k=1), C_full)
    )
    return LHS.reshape(*batch, NLayers * NQuad, NLayers * NQuad)


@jax.custom_jvp
def _block_tridiagonal_solve(D, A_upper, C_lower, RHS):
    """Solves the block tridiagonal system of `_coeffs_kernel` by block Thomas: block Gaussian elimination from the top
    layer down without pivoting between block rows (LU with partial pivoting within each diagonal block), then back
    substitution, each a `lax.scan` over the layers (the leading axis) and batched over the next axes.

    Row block r lists the intensities incident on layer r (downward at its top, upward at its bottom), so the leading
    block submatrix of order r + 1 is the problem of the slab of layers 0 to r with its incident intensities prescribed at
    both faces, which has a unique solution; no pivot block is singular. Eliminating the block row above is the adding of
    the slab above, whose reflection is bounded (refer to `docs/PORT_NOTES.md`).

    Arguments of _block_tridiagonal_solve (layers first, then the batch axes `...`)
    |   Variable   |             Shape              |
    | ------------ | ------------------------------ |
    | `D`          | `L x ... x NQuad x NQuad`      | Diagonal blocks
    | `A_upper`    | `L-1 x ... x NQuad/2 x NQuad`  | Upper halves of the subdiagonal blocks of row blocks 1 to L - 1 (the lower halves are 0)
    | `C_lower`    | `L-1 x ... x NQuad/2 x NQuad`  | Lower halves of the superdiagonal blocks of row blocks 0 to L - 2 (the upper halves are 0)
    | `RHS`        | `L x ... x NQuad`              |

    Returns the solution, of shape `L x ... x NQuad`. It is differentiated implicitly (`_block_tridiagonal_solve_jvp`).
    """
    _, _, Y, z = _block_tridiagonal_eliminate(D, A_upper, C_lower, RHS)
    return _block_tridiagonal_back(Y, C_lower, z)


@_block_tridiagonal_solve.defjvp
def _block_tridiagonal_solve_jvp(primals, tangents):
    """Implicit differentiation: the tangent solves the same system, reusing its factorization."""
    D, A_upper, C_lower, RHS = primals
    dD, dA_upper, dC_lower, dRHS = tangents
    lu, piv, Y, z = _block_tridiagonal_eliminate(D, A_upper, C_lower, RHS)
    x = _block_tridiagonal_back(Y, C_lower, z)
    N = A_upper.shape[-2]
    dLHS_x = jnp.einsum("l...ij, l...j -> l...i", dD, x)
    dLHS_x = dLHS_x.at[1:, ..., :N].add(jnp.einsum("l...ij, l...j -> l...i", dA_upper, x[:-1]))
    dLHS_x = dLHS_x.at[:-1, ..., N:].add(jnp.einsum("l...ij, l...j -> l...i", dC_lower, x[1:]))
    return x, _block_tridiagonal_back(Y, C_lower, _block_tridiagonal_forward(lu, piv, A_upper, dRHS - dLHS_x))


def _block_tridiagonal_eliminate(D, A_upper, C_lower, RHS):
    """Block Gaussian elimination down the layers for `_block_tridiagonal_solve` (same arguments): the LU factorizations
    `lu`, `piv` of the reduced diagonal blocks, `Y`, the last NQuad/2 columns of their inverses (but the last's), and
    `z`, the reduced right-hand sides solved with the reduced diagonal blocks."""
    N = A_upper.shape[-2]
    # The superdiagonal block of row block r - 1 is [0; C_lower_{r-1}], so its product with D_reduced^-1 is Y C_lower_{r-1}
    # with Y the last N columns of D_reduced^-1: the solves need N + 1 right-hand sides, not 2N + 1
    last_columns = jnp.broadcast_to(jnp.eye(2 * N)[:, N:], D.shape[1:-1] + (N,))

    def eliminate(carry, blocks):
        """Eliminates the subdiagonal block of row block r with the (reduced) row block r - 1."""
        D_reduced, RHS_reduced = carry  # Of row block r - 1
        A_upper_r, C_lower_rm1, D_r, RHS_r = blocks
        lu, piv = jax.scipy.linalg.lu_factor(D_reduced)
        Yz = jax.scipy.linalg.lu_solve((lu, piv), jnp.concatenate([last_columns, RHS_reduced[..., None]], axis=-1))
        Y, z = Yz[..., :-1], Yz[..., -1]
        # Only the upper half of row block r has a subdiagonal block
        D_r = D_r.at[..., :N, :].add(-(A_upper_r @ Y) @ C_lower_rm1)
        RHS_r = RHS_r.at[..., :N].add(-(A_upper_r @ z[..., None])[..., 0])
        return (D_r, RHS_r), (lu, piv, Y, z)

    (D_last, RHS_last), (lu, piv, Y, z) = lax.scan(eliminate, (D[0], RHS[0]), (A_upper, C_lower, D[1:], RHS[1:]))
    lu_last, piv_last = jax.scipy.linalg.lu_factor(D_last)
    z_last = jax.scipy.linalg.lu_solve((lu_last, piv_last), RHS_last[..., None])[..., 0]
    return (
        jnp.concatenate([lu, lu_last[None]]), jnp.concatenate([piv, piv_last[None]]), Y,
        jnp.concatenate([z, z_last[None]]),
    )


def _block_tridiagonal_forward(lu, piv, A_upper, RHS):
    """The `z` of `_block_tridiagonal_eliminate` for another right-hand side `RHS`, given its `lu` and `piv`."""
    N = A_upper.shape[-2]

    def forward(z_prev, blocks):
        lu_r, piv_r, A_upper_r, RHS_r = blocks
        RHS_r = RHS_r.at[..., :N].add(-(A_upper_r @ z_prev[..., None])[..., 0])
        z_r = jax.scipy.linalg.lu_solve((lu_r, piv_r), RHS_r[..., None])[..., 0]
        return z_r, z_r

    z_0 = jax.scipy.linalg.lu_solve((lu[0], piv[0]), RHS[0][..., None])[..., 0]
    _, z = lax.scan(forward, z_0, (lu[1:], piv[1:], A_upper, RHS[1:]))
    return jnp.concatenate([z_0[None], z])


def _block_tridiagonal_back(Y, C_lower, z):
    """Back substitution up the layers: the solution of `_block_tridiagonal_solve` from the `Y` and `z` of
    `_block_tridiagonal_eliminate`."""

    def back(x_next, blocks):
        Y_r, z_r, C_lower_r = blocks
        x_r = z_r - (Y_r @ (C_lower_r @ x_next[..., None]))[..., 0]
        return x_r, x_r

    _, x = lax.scan(back, z[-1], (Y, z[:-1], C_lower), reverse=True)
    return jnp.concatenate([x, z[-1:]])
