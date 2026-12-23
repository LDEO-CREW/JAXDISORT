from JAXDISORT.subroutines import (
    _poly_tau_derivative,
    _Fourier_error,
    _snap_mu,
    _is_concrete,
    _atleast_1d,
    _IOTS_NEAR_SINGULAR,
    compute_BC_Fourier_modes,
    compute_BDRF_Fourier_modes,
    exprel,
)
from JAXDISORT._solve_for_gen_and_part_sols import _asso_leg_table_by_offset

import numpy as np
import jax
import jax.numpy as jnp
from functools import partial


def _poly_particular_solution(Ncoeffs, coeffs, mu, tau):
    """Particular solution along the cosines `mu` (Nmu,), at each of `tau` (Ntau,), for a source function which is
    a polynomial in tau with the coefficients `coeffs` (Ntau, Nmu, Ncoeffs): the sum over k of mu^k times the
    k-th derivative of the polynomial. Returns an array of shape (Ntau, Nmu). Taking the power is safe since mu < 1."""
    return sum(mu**k * _poly_tau_derivative(Ncoeffs, coeffs, tau, k) for k in range(Ncoeffs))


def _build_IotS(
    process_tau,                        # Checks `tau` and `tau_derivative_order`; gives the layer index and delta-scaled `tau`
    boundary_beyond,                    # Function for the intensity which enters beyond the `NFourier` modes, or None
    um_bottom_neg,                      # Fourier modes of the downward intensity at the bottom boundary and quadrature nodes
    asso_leg_table,                     # Normalized associated Legendre table at `mu_arr_pos` (and `-mu0`) from the solver
    omega_times_Leg,                    # Scattering kernel coefficients from the solver, zero for its no-scattering shortcut
    G_collect,                          # Eigenvector matrices
    K_collect,                          # Eigenvalues
    B_collect,                          # Coefficient vectors of the direct beam particular solutions
    C_collect,                          # Coefficients of the eigenvectors
    mathscr_v_coeffs,                   # Polynomial coefficients of the particular solution for isotropic internal sources
    scaled_tau_arr_with_0,              # Delta-scaled lower boundary of layers with 0 inserted in front
    scaled_tau_refs,                    # Delta-scaled optical depth at which each exponential of the eigenvectors equals 1
    scale_tau,                          # Delta-scale factor for tau
    mu_arr_pos, W,                      # Upper hemisphere quadrature nodes and weights
    mu_arr_pos_times_W,                 # Their product
    N, NLeg, Nscoeffs,                  # Number of 1) upper hemisphere quadrature nodes; 2) phase function 3) isotropic source coefficients
    NFourier, NLayers, NBDRF,           # Number of 1) intensity Fourier modes; 2) layers; 3) BDRF Fourier modes
    BDRF,                               # BDRF Fourier modes (list) or BDRF (function)
    Nphi_BDRF,                          # Number of quadrature nodes for the Fourier modes of a BDRF function
    mu0, I0_div_4pi, phi0,              # Direct beam parameters
    there_is_beam_source,               # Is there a beam source?
    scaled_mu0_arr,                     # Cosine of the direct beam in each delta-scaled layer
    beam_arr_with_0,                    # Transmittance of the direct beam at each delta-scaled layer boundary
    reflected_beam,                     # The direct beam which the BDRF reflects, without the BDRF
    b_pos, b_neg,                       # Dirichlet BCs (floats or functions)
    Nphi_bpos, Nphi_bneg,               # Number of quadrature nodes for the Fourier modes of each BC function
    scaled_s_poly_coeffs,               # Delta-scaled polynomial coefficients of isotropic source
    there_is_iso_source,                # Is there an isotropic source?
):
    """Builds the intensity functions `u0` (the 0th Fourier mode) and `u` (all Fourier modes) at arbitrary polar
    angles -- which `jaxdisort` returns if `interpolate_mu=True` (`u` wrapped by the NT corrections if they apply) --
    via the integration of the source function (IotS) of Stamnes (1982),
    following the subroutines `TERPEV`, `TERPSO` and `USRINT` of Stamnes' DISORT.
    Refer to section 3.6.1 of the Comprehensive Documentation.
    Unlike PythonicDISORT, every path integrates over all layers, of which the layers that it does not cross are
    masked out; the computation at `mu` is the jitted `_hemisphere_modes_kernel`.

    Notable internal variables of _build_IotS
    |     Variable      |               Type / Shape               |
    | ----------------- | ---------------------------------------- |
    | `rates`           | `NFourier x NLayers x Nexp`              | Rate of each exponential term: the eigenvalues, then that of the direct beam
    | `refs`            | `NLayers x Nexp`                         | Delta-scaled optical depth at which each exponential term equals 1
    | `amplitudes`      | `NFourier x NLayers x Nexp`              | Coefficient of each exponential term: `C_collect`, then 1 for the direct beam
    | `moments_even`    | `Nm_driven x NLayers x NLeg/2 x NQuad/2` | Legendre moments of even offset (degree minus mode) of the eigenvectors
    | `moments_odd`     | `Nm_driven x NLayers x NLeg/2 x NQuad/2` | Same but of odd offset
    | `beam_moments`    | `Nm_driven x NLayers x NLeg`             | Legendre moments of the direct beam term
    | `poly_moments`    | `NLayers x NLeg x Nscoeffs`              | Legendre moments of the polynomial terms (mode 0)
    | `exp_boundaries`  | `NFourier x NLayers x 2 x Nexp`          | Each exponential term, times its amplitude, at the top and bottom of its layer
    | `coeffs`          | `Nm_src x Nlayers x Nmu x Nexp`          | Source function coefficients at `mu`, before `amplitudes`, of the exponentials
    | `integrals_whole` | `Nm_src x Nlayers x Nmu`                 | Integral of the source function over each layer if a path crosses it whole
    | `integrals_last`  | `Nm x Ntau x Nmu`                        | Integral of the source function over the last segment of each path
    """
    st0 = scaled_tau_arr_with_0
    # The exponentials of the eigenvectors equal 1 at the top of their layer if their eigenvalue is negative, else at its bottom.
    # The direct beam is one more exponential, which equals 1 at the top of the layer; the transmittance of
    # the beam down to there is instead part of `beam_moments`.
    rates, amplitudes, refs = K_collect, C_collect, scaled_tau_refs
    if there_is_beam_source:
        rates = jnp.concatenate([rates, jnp.broadcast_to(-1 / scaled_mu0_arr[None, :, None], (NFourier, NLayers, 1))], axis=2)
        amplitudes = jnp.concatenate([amplitudes, jnp.ones((NFourier, NLayers, 1))], axis=2)
        refs = jnp.concatenate([refs, st0[:-1, None]], axis=1)
    # Fourier modes >= 1 vanish identically unless the direct beam or the BCs drive them (decided where not traced)
    Nm_driven = (
        NFourier if there_is_beam_source or not _is_concrete(C_collect) or np.any(np.asarray(C_collect[1:])) else 1
    )
    # Each exponential term, times its amplitude, at the top and at the bottom of its layer; (NFourier, NLayers, 2, Nexp)
    exp_boundaries = amplitudes[:, :, None, :] * jnp.exp(
        rates[:, :, None, :] * (jnp.stack([st0[:-1], st0[1:]], axis=1)[:, :, None] - refs[:, None, :])
    )

    # Legendre moments of the terms of the quadrature solution, which are independent of the evaluation points.
    # Their product with the associated Legendre functions at `mu` gives the coefficients of the terms
    # of the source function at `mu`. Row r of the moments of Fourier mode m has degree m + r, and
    # the rows beyond degree NLeg - 1 vanish because the associated Legendre table does.
    # --------------------------------------------------------------------------------------------------------------------------
    # Coefficients of the scattering kernel as in the solver, which neglects the scattering of some (mode, layer) pairs
    c = jnp.swapaxes(omega_times_Leg[:, :Nm_driven], 0, 1)                             # (Nm_driven, NLayers, NLeg)
    # The associated Legendre functions at the downward quadrature nodes are those at the upward nodes,
    # negated for the odd rows
    asso_leg = asso_leg_table[:Nm_driven, None, :, :]                                   # (Nm_driven, 1, NLeg, N or N + 1)
    c_asso_leg_W = c[:, :, :, None] * (asso_leg[:, :, :, :N] * W)                       # (Nm_driven, NLayers, NLeg, N)
    signs = (-1.0) ** np.arange(NLeg)

    G_same, G_swap = G_collect[:Nm_driven, :, :N, :N], G_collect[:Nm_driven, :, N:, :N]
    precomputed = dict(
        moments_even=c_asso_leg_W[:, :, 0::2, :] @ (G_same + G_swap),
        moments_odd=c_asso_leg_W[:, :, 1::2, :] @ (G_same - G_swap),
        beam_moments=None,
        poly_moments=None,
        rates=rates,
        amplitudes=amplitudes,
        refs=refs,
        exp_boundaries=exp_boundaries,
        scaled_tau_arr_with_0=st0,
        scale_tau=scale_tau,
    )

    # The direct beam and the isotropic source are themselves terms of the source function
    if there_is_beam_source:
        precomputed["beam_moments"] = beam_arr_with_0[:-1, None] * (
            (c_asso_leg_W @ B_collect[:Nm_driven, :, :N, None])[:, :, :, 0]
            + signs * (c_asso_leg_W @ B_collect[:Nm_driven, :, N:, None])[:, :, :, 0]
            + 2 * I0_div_4pi * (2 - (np.arange(Nm_driven) == 0))[:, None, None] * c * asso_leg[:, :, :, N]
        )
    if there_is_iso_source:
        poly_moments = c_asso_leg_W[0] @ mathscr_v_coeffs[:, :N, :] + signs[:, None] * (
            c_asso_leg_W[0] @ mathscr_v_coeffs[:, N:, :]
        )
        precomputed["poly_moments"] = poly_moments.at[:, 0, :].add(scaled_s_poly_coeffs)

    # Intensity at the boundary where the paths start
    # --------------------------------------------------------------------------------------------------------------------------
    # The cosines of the incident directions at which the BDRF reflects into `mu`: the quadrature nodes and,
    # for the direct beam, `mu0`.
    if there_is_beam_source:
        incident_mu = np.append(mu_arr_pos, np.asarray(mu0)) if _is_concrete(mu0) else jnp.append(mu_arr_pos, mu0)
    else:
        incident_mu = mu_arr_pos

    def _boundary_modes(upward, Nm, b_at_mu, BDRF_at_mu):
        """The first `Nm` Fourier modes of the intensity which enters the atmosphere along the cosines `mu` (Nmu,)
        of one hemisphere (upward if `upward`): the Dirichlet BC, given its Fourier modes `b_at_mu` (Nm, Nmu) at `mu`,
        plus, at the bottom boundary, the reflection by the BDRF of the downward intensity and of the direct beam,
        given the BDRF Fourier modes `BDRF_at_mu` at `mu` and `incident_mu` (None if downward).
        Returns an array of shape (Nm, Nmu).
        """
        modes = b_at_mu
        Nm_BDRF = min(Nm, NBDRF)
        if upward and Nm_BDRF > 0:
            modes = modes.at[:Nm_BDRF].add(
                (1 + (np.arange(Nm_BDRF) == 0))[:, None]
                * jnp.einsum("mij, mj -> mi", BDRF_at_mu[:Nm_BDRF, :, :N] * mu_arr_pos_times_W, um_bottom_neg[:Nm_BDRF])
            )
            if there_is_beam_source:
                modes = modes.at[:Nm_BDRF].add(reflected_beam * BDRF_at_mu[:Nm_BDRF, :, N])
        return modes

    # Fourier modes of the intensity at (`mu`, `tau`)
    # --------------------------------------------------------------------------------------------------------------------------
    def _hemisphere_modes(upward, mu, l, t, tau_derivative_order, Nm, b_at_mu, BDRF_at_mu):
        """`tau`-derivative of order `tau_derivative_order` of the first `Nm` Fourier modes of the intensity at the
        cosines `mu` (Nmu,) of one hemisphere (upward if `upward`) and the optical depths with layer indices `l` and
        delta-scaled values `t` (from `process_tau`); (Nm, Nmu, Ntau). `b_at_mu` and `BDRF_at_mu` are as in
        `_boundary_modes`."""
        # The Fourier modes >= 1 of the source function vanish at mu = +-1 (decided where `mu` is not traced).
        Nm_src = min(Nm, Nm_driven) if not _is_concrete(mu) or np.any(np.abs(np.asarray(mu)) < 1) else 1
        return _hemisphere_modes_kernel(
            precomputed, jnp.asarray(mu), l, t, _boundary_modes(upward, Nm, b_at_mu, BDRF_at_mu),
            upward=upward, tau_derivative_order=tau_derivative_order, Nm=Nm, Nm_src=Nm_src,
            NLeg=NLeg, NLayers=NLayers, Nscoeffs=Nscoeffs,
        )

    def _um(mu, l, scaled_tau, tau_derivative_order, Nm, Nm_BDRF):
        """`tau`-derivative of order `tau_derivative_order` of the first `Nm` Fourier modes of the intensity at the
        polar angle cosines `mu` (from `_snap_mu`) and the optical depths with layer indices `l` and delta-scaled values
        `scaled_tau` (from `process_tau`); (Nm, Nmu, Ntau). Also returns, for `_boundary_beyond`, the first `Nm` Fourier
        modes of the BCs at `mu` and the first `Nm_BDRF` BDRF Fourier modes at the upward `mu` and `incident_mu`, as a
        dictionary keyed by hemisphere (True for upward). Where `mu` is traced, both hemispheres are computed at every
        `|mu|` and each `mu` takes that of its sign."""
        if _is_concrete(mu):
            hemispheres = {True: mu > 0, False: mu <= 0}
            hemispheres = {upward: mask for upward, mask in hemispheres.items() if np.any(mask)}
            mus = {upward: mu[mask] for upward, mask in hemispheres.items()}
        else:
            hemispheres = {True: mu > 0, False: mu <= 0}
            mus = {True: jnp.abs(mu), False: -jnp.abs(mu)}
        um = jnp.zeros((Nm, mu.size, l.size))
        boundary = {}
        for upward, mu_h in mus.items():
            mask = hemispheres[upward]
            if upward:
                b_at_mu = compute_BC_Fourier_modes(b_pos, mu_h, phi0, Nm, Nphi_bpos)
                BDRF_at_mu = compute_BDRF_Fourier_modes(BDRF, mu_h, incident_mu, Nm_BDRF, Nphi_BDRF)
            else:
                b_at_mu = compute_BC_Fourier_modes(b_neg, -mu_h, phi0, Nm, Nphi_bneg)
                BDRF_at_mu = None
            um_h = _hemisphere_modes(upward, mu_h, l, scaled_tau, tau_derivative_order, Nm, b_at_mu, BDRF_at_mu)
            if _is_concrete(mu):
                um = um.at[:, np.flatnonzero(mask), :].set(um_h)
            else:
                um = jnp.where(mask[None, :, None], um_h, um)
            boundary[upward] = (mu_h, b_at_mu, BDRF_at_mu)
        return um, boundary


    # The two intensity functions
    # --------------------------------------------------------------------------------------------------------------------------
    def u0(mu, tau, tau_derivative_order=0):
        """
        Zeroth Fourier mode of the intensity with arguments `(mu, tau)` each of type array or float.
        Returns an array with axes corresponding to variation with `mu` and `tau` respectively.
        Pass `tau_derivative_order = 1` or `-1` (defaults to `0`)
        to switch to the derivative or an antiderivative of this function with respect to `tau`.
        """
        mu = _snap_mu(_atleast_1d(mu))
        l, scaled_tau = process_tau(_atleast_1d(tau), tau_derivative_order)
        return jnp.squeeze(_um(mu, l, scaled_tau, tau_derivative_order, 1, min(1, NBDRF))[0][0])[()]

    def _u_with_last_mode(mu, tau, phi, tau_derivative_order):
        """The intensity, unsqueezed (Nmu, Ntau, Nphi), its last Fourier mode (Nmu, Ntau) and that mode's cosines
        (Nphi,): the body of `u`, also used by the NT corrections for the Fourier error."""
        mu = _snap_mu(_atleast_1d(mu))
        tau = _atleast_1d(tau)
        phi = _atleast_1d(phi)  # NumPy where not traced: the BC and BDRF functions may be NumPy
        l, scaled_tau = process_tau(tau, tau_derivative_order)
        um, boundary = _um(mu, l, scaled_tau, tau_derivative_order, NFourier, NBDRF)
        cosines = jnp.cos(np.arange(NFourier)[:, None] * (phi0 - phi)[None, :])
        u = (um.reshape(NFourier, -1).T @ cosines).reshape(mu.size, tau.size, phi.size)
        # The Fourier modes of the BCs at `mu` and those of the BDRF at the upward `mu` and `mu0`
        if boundary_beyond is not None:
            for upward, (mu_h, b_at_mu, BDRF_at_mu) in boundary.items():
                beyond = boundary_beyond(
                    upward, mu_h, b_at_mu, None if BDRF_at_mu is None else BDRF_at_mu[:, :, N:], l, scaled_tau, phi,
                    cosines, tau_derivative_order,
                )
                if _is_concrete(mu):
                    u = u.at[np.flatnonzero(mu > 0 if upward else mu <= 0)].add(beyond)
                else:
                    u = u + jnp.where((mu > 0 if upward else mu <= 0)[:, None, None], beyond, 0)

        return u, um[-1], cosines[-1]

    def u(mu, tau, phi, tau_derivative_order=0, return_Fourier_error=False):
        """
        Intensity function with arguments `(mu, tau, phi)` each of type array or float.
        Returns an array with axes corresponding to variation with `mu, tau, phi` respectively.
        Pass `tau_derivative_order = 1` or `-1` (defaults to `0`)
        to switch to the derivative or an antiderivative of this function with respect to `tau`.
        Pass `return_Fourier_error = True` (defaults to `False`) to also return the
        Cauchy / Fourier convergence evaluation (type: 0-d array) for the last Fourier term,
        i.e. to return the tuple `(intensity, error)`.
        """
        u, um_last, cos_last = _u_with_last_mode(mu, tau, phi, tau_derivative_order)
        if return_Fourier_error:
            return jnp.squeeze(u)[()], _Fourier_error(um_last, cos_last, u)
        return jnp.squeeze(u)[()]

    u._with_last_mode = _u_with_last_mode  # Attach the function, for the NT corrections
    return u0, u


def _segment_integrals(coeffs, rate, exp_start, exp_end, path, attenuation, mu):
    """Integral over path segments of the exponential terms of the source function, attenuated along the path
    to the end of each segment. The integral of each exponential is
    (its value at the end - its attenuated value at the start) / (1 - mu * rate).

    Arguments of _segment_integrals
    |         Variable          |           Shape             |
    | ------------------------- | --------------------------- |
    | `coeffs`                  | `Nm_src x Nseg x Nmu x Nexp` | Coefficients of the exponentials in the source function, before `amplitudes`
    | `rate`                    | `Nm_src x Nseg x Nexp`      |
    | `exp_start`, `exp_end`    | `Nm_src x Nseg x Nexp`      | Each exponential, times its amplitude, at the start and end of the segment
    | `path`, `attenuation`     | `Nseg x Nmu`                | Optical length of the segment along `mu` and the attenuation along it
    | `mu`                      | `Nmu`                       |

    Returns an array of shape `Nm_src x Nseg x Nmu`.
    """
    denom = 1 - mu[:, None] * rate[:, :, None, :]                                       # (Nm_src, Nseg, Nmu, Nexp)
    exp_integrals = exp_end[:, :, None, :] - attenuation[:, :, None] * exp_start[:, :, None, :]
    # Near the removable singularity the integral is evaluated through phi1, which is exact at the singularity.
    # Its argument `x` is the rate, per unit `path`, at which the integrand decays back along the path;
    # if `x` is negative the integrand is largest at the start of the segment and is referenced to there.
    near = jnp.abs(denom) < _IOTS_NEAR_SINGULAR
    x = denom * path[:, :, None]
    phi1 = exprel(-jnp.abs(x))    # 1 at x = 0
    exp_integrals = jnp.where(
        near,
        (path[:, :, None] * phi1) * jnp.where(
            x >= 0, exp_end[:, :, None, :], attenuation[:, :, None] * exp_start[:, :, None, :]
        ),
        exp_integrals / jnp.where(near, 1, denom),
    )
    return jnp.einsum("isak, isak -> isa", coeffs, exp_integrals)


@partial(
    jax.jit,
    static_argnames=("upward", "tau_derivative_order", "Nm", "Nm_src", "NLeg", "NLayers", "Nscoeffs"),
)
def _hemisphere_modes_kernel(
    precomputed, mu, l, t, boundary_modes, *, upward, tau_derivative_order, Nm, Nm_src, NLeg, NLayers, Nscoeffs,
):
    """The computation of `_hemisphere_modes` (in `_build_IotS`), given the `precomputed` arrays of `_build_IotS` and
    the Fourier modes `boundary_modes` (Nm, Nmu) of the intensity which enters the atmosphere along `mu`."""
    st0 = precomputed["scaled_tau_arr_with_0"]
    rates, amplitudes, refs = precomputed["rates"], precomputed["amplitudes"], precomputed["refs"]
    exp_boundaries = precomputed["exp_boundaries"]
    there_is_beam_source = precomputed["beam_moments"] is not None
    there_is_iso_source = precomputed["poly_moments"] is not None
    Ntau, Nmu = l.size, mu.size
    abs_mu = jnp.abs(mu)

    # A path along `mu` to `tau` starts at the bottom boundary if upward, else at the top boundary, crosses whole
    # layers and ends with a last segment within the layer of `tau`. Every layer is a candidate for the whole layers
    # which it crosses, of which those that the path does not cross are masked out below by `from_whole`.
    start, end = (1, 0) if upward else (0, 1)    # Offsets of the boundaries of a layer where paths enter and exit it
    # Delta-scaled optical depths at the start and end of the path across each layer and at the start of
    # each last segment, the optical length of each along `mu` and the attenuation along it
    t_whole_start = st0[start : NLayers + start]                                     # (NLayers,)
    t_whole_end = st0[end : NLayers + end]
    t_last_start = st0[l + start]                                                    # (Ntau,)
    path_whole = jnp.abs(t_whole_end - t_whole_start)[:, None] / abs_mu[None, :]     # (NLayers, Nmu)
    # Signed, not through `abs`: JAX takes the derivative of `abs` at 0 (`t` at the start) to be 1, which is wrong if upward
    path_last = (end - start) * (t - t_last_start)[:, None] / abs_mu[None, :]        # (Ntau, Nmu)
    attenuation_whole, attenuation_last = jnp.exp(-path_whole), jnp.exp(-path_last)

    # Coefficients at `mu` of the exponential terms of the source function in each layer, before `amplitudes`.
    asso_leg = _asso_leg_table_by_offset(mu, Nm_src, NLeg, 1)                        # (Nm_src, NLeg, Nmu)
    asso_leg_even = jnp.swapaxes(asso_leg[:, 0::2], 1, 2)                            # (Nm_src, Nmu, NLeg/2)
    asso_leg_odd = jnp.swapaxes(asso_leg[:, 1::2], 1, 2)
    even = asso_leg_even[:, None, :, :] @ precomputed["moments_even"][:Nm_src]       # (Nm_src, NLayers, Nmu, N)
    odd = asso_leg_odd[:, None, :, :] @ precomputed["moments_odd"][:Nm_src]
    coeffs = [even + odd, even - odd]
    if there_is_beam_source:
        coeffs.append((precomputed["beam_moments"][:Nm_src] @ asso_leg)[..., None])
    coeffs = jnp.concatenate(coeffs, axis=-1)                                        # (Nm_src, NLayers, Nmu, Nexp)
    coeffs_last = coeffs[:, l, :, :]                                                 # (Nm_src, Ntau, Nmu, Nexp)

    # Integrals of the exponential terms of the source function over the whole layers and over the last segments
    integrals_whole = _segment_integrals(
        coeffs, rates[:Nm_src], exp_boundaries[:Nm_src, :, start, :], exp_boundaries[:Nm_src, :, end, :],
        path_whole, attenuation_whole, mu,
    )                                                                                # (Nm_src, NLayers, Nmu)
    rate_last = rates[:Nm_src, l, :]                                                 # (Nm_src, Ntau, Nexp)
    exp_last = amplitudes[:Nm_src, l, :] * jnp.exp(rate_last * (t[:, None] - refs[l, :]))
    integrals_last = jnp.zeros((Nm, Ntau, Nmu)).at[:Nm_src].set(
        _segment_integrals(coeffs_last, rate_last, exp_boundaries[:Nm_src, l, start, :], exp_last, path_last, attenuation_last, mu)
    )
    # Source function at each `tau` (its antiderivative if `tau_derivative_order` is -1)
    sources = jnp.zeros((Nm, Ntau, Nmu))
    if tau_derivative_order != 0:
        sources = sources.at[:Nm_src].set(jnp.einsum(
            "itak, itk -> ita", coeffs_last, exp_last * rate_last ** min(tau_derivative_order, 0)
        ))

    # The polynomial terms of the source function (mode 0); the constant of their antiderivative is such that
    # the antiderivative of the intensity is that of the quadrature solution at the quadrature nodes
    if there_is_iso_source:
        poly = asso_leg[0].T @ precomputed["poly_moments"]                           # (NLayers, Nmu, Nscoeffs)
        poly_last = poly[l]
        integrals_whole = integrals_whole.at[0].add(_poly_particular_solution(Nscoeffs, poly, mu, t_whole_end) - (
            attenuation_whole * _poly_particular_solution(Nscoeffs, poly, mu, t_whole_start)
        ))
        integrals_last = integrals_last.at[0].add(_poly_particular_solution(Nscoeffs, poly_last, mu, t) - attenuation_last * (
            _poly_particular_solution(Nscoeffs, poly_last, mu, t_last_start)
        ))
        if tau_derivative_order == 1:
            sources = sources.at[0].add(_poly_tau_derivative(Nscoeffs, poly_last, t, 0))
        elif tau_derivative_order == -1:
            sources = sources.at[0].add(_poly_tau_derivative(Nscoeffs, poly_last, t, -1) - mu * (
                _poly_particular_solution(Nscoeffs, poly_last, mu, jnp.zeros(Ntau))
            ))

    # Intensity at the start of the last segment of each path: the intensity which enters the atmosphere and
    # the integrals over the whole layers which the path crosses, each attenuated along the path from there.
    # `from_whole` is the distance in delta-scaled optical depth from the end of each layer to the start of
    # each last segment, and is negative if the path to that last segment does not cross that layer.
    from_boundary = jnp.abs(t_last_start - st0[-1 if upward else 0])                 # (Ntau,)
    from_whole = (t_last_start[:, None] - t_whole_end[None, :]) * (-1 if upward else 1)     # (Ntau, NLayers)
    attenuation_from_whole = jnp.where(
        from_whole[:, :, None] >= 0, jnp.exp(-jnp.abs(from_whole)[:, :, None] / abs_mu[None, None, :]), 0
    )
    um = boundary_modes[:, None, :] * jnp.exp(-from_boundary[:, None] / abs_mu[None, :])
    um = um.at[:Nm_src].add(jnp.einsum("mna, tna -> mta", integrals_whole, attenuation_from_whole))
    um = um * attenuation_last + integrals_last                                      # (Nm, Ntau, Nmu)

    # The transfer equation along `mu` gives the derivative and an antiderivative with respect to the delta-scaled tau
    if tau_derivative_order == 1:
        um = (um - sources) / mu
    elif tau_derivative_order == -1:
        um = mu * um + sources
    return jnp.swapaxes(um * precomputed["scale_tau"][l][:, None] ** tau_derivative_order, 1, 2)
