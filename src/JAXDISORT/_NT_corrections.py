from JAXDISORT import subroutines
from JAXDISORT.subroutines import _is_concrete, _atleast_1d, _legendre_p_all, _Fourier_error, exprel, _IMS_TAYLOR_RADIUS
from JAXDISORT._solve_for_gen_and_part_sols import _asso_leg_table_by_offset

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
from functools import partial


def _NT_corrections(
    u_star,                             # Delta-M scaled, uncorrected intensity function
    NT_cor,                             # Perform NT corrections?
    IMS_cor,                            # Include the IMS correction? (not with the pseudo-spherical correction)
    interpolate_mu,                     # Does `u_star` take `mu` as its first argument?
    tau_arr,                            # Lower boundary of layers
    tau_arr_with_0,                     # Lower boundary of layers with 0 inserted in front
    thickness_arr,                      # Thickness of each layer
    omega_arr,                          # Single-scattering albedos
    f_arr,                              # Fractional scattering into peak for each layer
    Leg_coeffs_all,                     # All available unweighted phase function Legendre coefficients
    weighted_scaled_Leg_coeffs,         # Weighted delta-M scaled phase function Legendre coefficients used by the solver
    NLeg, NLeg_all,                     # Number of phase function Legendre coefficients 1) used by the solver; 2) available
    NFourier,                           # Number of intensity Fourier modes
    NLayers,                            # Number of layers
    mu_arr_pos,                         # Upper hemisphere quadrature nodes (cosine polar angles)
    scale_tau,                          # Delta-scale factor for tau
    scaled_tau_arr_with_0,              # Delta-scaled lower boundary of layers with 0 inserted in front
    process_tau,                        # Checks `tau` and `tau_derivative_order`; gives the layer index and delta-scaled `tau`
    scaled_thickness_arr,               # Delta-scaled thickness of each layer
    scaled_omega_arr,                   # Delta-scaled single-scattering albedos
    mu0, phi0, I0_div_4pi,              # Direct beam parameters
    scaled_mu0_arr,                     # Cosine of the direct beam in each delta-scaled layer
    scaled_slant_tau_arr_with_0,        # Slant optical depth of the direct beam at each delta-scaled layer boundary
    beam_arr_with_0,                    # Transmittance of the direct beam at each delta-scaled layer boundary
    there_is_beam_source,               # Is there a beam source?
):
    """Performs the Nakajima-Tanaka (NT) corrections on the intensity, but not the flux, if `NT_cor`
    and if the corrections are applicable, excluding the IMS correction unless `IMS_cor`.
    Returns the intensity function `u`, which is otherwise `u_star`.
    The corrections are evaluated at the quadrature nodes or, if `interpolate_mu`, at the `mu` values
    which are passed to `u`.
    This function is wrapped by the `jaxdisort` function.
    It should be called through `jaxdisort` and never directly.
    It has many seemingly redundant arguments to maximize precomputation in `jaxdisort`.
    See PythonicDISORT's Jupyter Notebook (the Comprehensive Documentation), especially section 3.7, for documentation,
    explanation and derivation.
    Where `f_arr` or `omega_arr` are traced, whether the corrections apply (some `f_arr > 0` and some `omega_arr > 0`)
    is a mask on them instead of a branch.
    Unlike PythonicDISORT 2.0.1, the TMS correction subtracts the single scattering by the delta-M phase function only
    in the `NFourier` Fourier modes of `u_star` (section 3.7.1), so the corrected single scattering is exact whatever
    `NFourier`; and with the corrections the Fourier error of `u` is the relative change of the corrected intensity
    from its last Fourier mode, which is that mode less its delta-M single scattering.

    Arguments of _NT_corrections
    |            Variable            |       Type / Shape       |
    | ------------------------------ | ------------------------ |
    | `u_star`                       | function                 |
    | `NT_cor`                       | boolean                  |
    | `IMS_cor`                      | boolean                  |
    | `interpolate_mu`               | boolean                  |
    | `tau_arr`                      | `NLayers`                |
    | `tau_arr_with_0`               | `NLayers + 1`            |
    | `thickness_arr`                | `NLayers`                |
    | `omega_arr`                    | `NLayers`                |
    | `f_arr`                        | `NLayers`                |
    | `Leg_coeffs_all`               | `NLayers x NLeg_all`     |
    | `weighted_scaled_Leg_coeffs`   | `NLayers x NLeg`         |
    | `NLeg`                         | scalar                   |
    | `NLeg_all`                     | scalar                   |
    | `NFourier`                     | scalar                   |
    | `NLayers`                      | scalar                   |
    | `mu_arr_pos`                   | `NQuad/2`                |
    | `scale_tau`                    | `NLayers`                |
    | `scaled_tau_arr_with_0`        | `NLayers + 1`            |
    | `process_tau`                  | function                 |
    | `scaled_thickness_arr`         | `NLayers`                |
    | `scaled_omega_arr`             | `NLayers`                |
    | `mu0`                          | scalar                   |
    | `phi0`                         | scalar                   |
    | `I0_div_4pi`                   | scalar                   |
    | `scaled_mu0_arr`               | `NLayers`                |
    | `scaled_slant_tau_arr_with_0`  | `NLayers + 1`            |
    | `beam_arr_with_0`              | `NLayers + 1`            |
    | `there_is_beam_source`         | boolean                  |

    Notable internal variables of _NT_corrections
    |          Variable            |        Type / Shape        |
    | ---------------------------- | -------------------------- |
    | `TMS_Leg_coeffs`             | `NLayers x NLeg_all`       |
    | `TMS_mode_coeffs`            | `Nmodes x NLayers x NLeg`  | Fourier modes `NFourier - 1` to `NLeg - 1`; row r of mode m has degree m + r
    | `cumsum_fw`                  | `NLayers`                  |
    | `omega_f_avg`                | `NLayers + 1`              |
    | `Leg_coeffs_residue`         | `NLayers x NLeg_all`       |
    | `Leg_coeffs_residue_avg`     | `(NLayers + 1) x NLeg_all` |
    | `IMS_Leg_coeffs`             | `(NLayers + 1) x NLeg_all` |
    """
    # NT corrections require a beam source, delta-M scaling (`f_arr > 0`), scattering
    # (`omega_arr > 0`) and a truncated phase function (`NLeg < NLeg_all`)
    if not (NT_cor and there_is_beam_source and NLeg < NLeg_all):
        return u_star
    if _is_concrete(f_arr, omega_arr):
        if not (np.any(np.asarray(f_arr) > 0) and np.any(np.asarray(omega_arr) > 0)):
            return u_star
        applicable = True
    else:
        applicable = jnp.any(f_arr > 0) & jnp.any(omega_arr > 0)

    ############################################################ Setup ############################################################
    # Quantities used by the NT corrections which are independent of the evaluation points

    # The phase function Legendre coefficients which the delta-M method removes: f below `NLeg`, beyond it all of them
    Leg_coeffs_residue = jnp.asarray(Leg_coeffs_all).at[:, :NLeg].set(jnp.broadcast_to(f_arr[:, None], (NLayers, NLeg)))

    # TMS corrections: weighted Legendre coefficients of `mathscr_B` for each layer, without its factor that depends on `mu`
    # --------------------------------------------------------------------------------------------------------------------------
    TMS_Leg_coeffs = (scaled_omega_arr * I0_div_4pi / (1 - f_arr))[:, None] * (
        (2 * np.arange(NLeg_all) + 1)[None, :] * Leg_coeffs_residue
    )
    # The above subtracts the single scattering by the delta-M phase function in every Fourier mode, but `u_star` holds only
    # the first `NFourier`: the modes from `NFourier` on are added back. Mode `NFourier - 1` is the last term of the Fourier
    # error. Their coefficients, at -mu0, of the associated Legendre functions at the evaluation points
    modes = np.arange(NFourier - 1, NLeg)
    degrees = np.minimum(modes[:, None] + np.arange(NLeg)[None, :], NLeg - 1)    # The table vanishes beyond NLeg - 1
    TMS_mode_coeffs = (
        ((2 - (modes == 0))[:, None, None] * I0_div_4pi) * scaled_omega_arr[None, :, None]
        * jnp.moveaxis(weighted_scaled_Leg_coeffs[:, degrees], 0, 1)
        * _asso_leg_table_by_offset(-jnp.atleast_1d(mu0), NLeg, NLeg)[NFourier - 1 :, None, :, 0]
    )                                                                    # (Nmodes, NLayers, NLeg)
    # --------------------------------------------------------------------------------------------------------------------------

    # IMS corrections
    # --------------------------------------------------------------------------------------------------------------------------
    if IMS_cor:
        weights = omega_arr * thickness_arr
        cumsum_fw = jnp.cumsum(f_arr * weights)                            # (NLayers,)
        # The product of the averages of omega and f, in which the sum of `weights` cancels
        omega_f_avg = cumsum_fw / tau_arr                                  # (NLayers,)
        # Guarded division: where `cumsum_fw` is zero so is `IMS_scalar`, hence also `IMS_Leg_coeffs`
        Leg_coeffs_residue_avg = (
            jnp.cumsum(Leg_coeffs_residue * weights[:, None], axis=0)
            / jnp.where(cumsum_fw == 0, 1, cumsum_fw)[:, None]
        )                                                                # (NLayers, NLeg_all)
        omega_f_avg = jnp.concatenate([omega_f_avg[:1], omega_f_avg])
        Leg_coeffs_residue_avg = jnp.concatenate(
            [Leg_coeffs_residue_avg[:1], Leg_coeffs_residue_avg], axis=0
        )

        scaled_mu0 = mu0 / (1 - omega_f_avg)                             # (NLayers + 1,)
        IMS_scalar = I0_div_4pi * omega_f_avg**2 / (1 - omega_f_avg)     # (NLayers + 1,)
        # Weighted Legendre coefficients of the IMS correction at each layer boundary, including its scalar factor
        IMS_Leg_coeffs = (IMS_scalar[:, None] * (2 * np.arange(NLeg_all) + 1)[None, :]) * (
            2 * Leg_coeffs_residue_avg - Leg_coeffs_residue_avg**2
        )                                                                # (NLayers + 1, NLeg_all)
    else:
        scaled_mu0 = IMS_Leg_coeffs = None
    # --------------------------------------------------------------------------------------------------------------------------

    ###############################################################################################################################
    ##################################################### Apply NT Corrections ####################################################
    static = dict(
        TMS_Leg_coeffs=TMS_Leg_coeffs, TMS_mode_coeffs=TMS_mode_coeffs, IMS_Leg_coeffs=IMS_Leg_coeffs, scaled_mu0=scaled_mu0,
        tau_arr_with_0=tau_arr_with_0, scale_tau=scale_tau, scaled_tau_arr_with_0=scaled_tau_arr_with_0,
        scaled_thickness_arr=scaled_thickness_arr, scaled_mu0_arr=scaled_mu0_arr,
        scaled_slant_tau_arr_with_0=scaled_slant_tau_arr_with_0, beam_arr_with_0=beam_arr_with_0, mu0=mu0, phi0=phi0,
    )

    def _NT_corrections_at(mu_pos, abs_mu_neg, tau, phi, tau_derivative_order, Fourier_error):
        """NT (TMS + IMS) corrections, or their `tau`-derivative of order `tau_derivative_order`, at the upward
        `mu_pos` and the downward `-abs_mu_neg`, in that order, times whether the corrections apply.
        Returns an (Npos + Nneg, Ntau, Nphi) array, with one more `phi` column if `Fourier_error`: the delta-M single
        scattering of Fourier mode `NFourier - 1` without its cosine."""
        l, scaled_tau = process_tau(tau, tau_derivative_order)
        corrections = _NT_corrections_kernel(
            static, jnp.asarray(mu_pos), jnp.asarray(abs_mu_neg), jnp.asarray(tau), l, scaled_tau, phi,
            tau_derivative_order=tau_derivative_order, IMS_cor=IMS_cor, NLayers=NLayers, NLeg_all=NLeg_all,
            NLeg=NLeg, NFourier=NFourier, Fourier_error=Fourier_error,
        )
        return corrections if applicable is True else jnp.where(applicable, corrections, 0)

    ###############################################################################################################################

    if interpolate_mu:

        def u_corrected(mu, tau, phi, tau_derivative_order=0, return_Fourier_error=False):
        # The corrected intensity: `u_star` plus the TMS and IMS corrections evaluated at the same `mu` values

            # Snapped before `u_star` is called, so the warning is issued once
            mu = subroutines._snap_mu(_atleast_1d(mu))
            tau = _atleast_1d(tau)
            phi = _atleast_1d(phi)  # NumPy where not traced: the BC and BDRF functions may be NumPy

            args = (tau, phi, tau_derivative_order, return_Fourier_error)
            if _is_concrete(mu):
                mask_pos = mu > 0
                Nmu_pos = np.count_nonzero(mask_pos)
                if Nmu_pos == mu.size:
                    NT_corrections = _NT_corrections_at(mu, mu[:0], *args)
                elif Nmu_pos == 0:
                    NT_corrections = _NT_corrections_at(mu[:0], -mu, *args)
                else:
                    mask_neg = ~mask_pos
                    unordered = _NT_corrections_at(mu[mask_pos], -mu[mask_neg], *args)
                    # Return to the original `mu` ordering
                    order = np.argsort(np.concatenate([np.flatnonzero(mask_pos), np.flatnonzero(mask_neg)]))
                    NT_corrections = unordered[order]
            else:
                # Both hemispheres at every |mu|, each `mu` taking that of its sign
                both = _NT_corrections_at(jnp.abs(mu), jnp.abs(mu), *args)
                NT_corrections = jnp.where((mu > 0)[:, None, None], both[: mu.size], both[mu.size :])

            # The corrected intensity, with its Fourier error if requested
            if return_Fourier_error:
                u, um_last, cos_last = u_star._with_last_mode(mu, tau, phi, tau_derivative_order)
                u = u + NT_corrections[:, :, :-1]
                return jnp.squeeze(u)[()], _Fourier_error(um_last - NT_corrections[:, :, -1], cos_last, u)
            return u_star(mu, tau, phi, tau_derivative_order) + jnp.squeeze(NT_corrections)[()]

    else:

        # --------------------------------------------------------------------------------------------------------------------------
        def u_corrected(tau, phi, tau_derivative_order=0, return_Fourier_error=False):
        # The corrected intensity: `u_star` plus the TMS and IMS corrections evaluated at the quadrature nodes

            tau = _atleast_1d(tau)
            phi = _atleast_1d(phi)  # NumPy where not traced: the BC and BDRF functions may be NumPy
            NT_corrections = _NT_corrections_at(mu_arr_pos, mu_arr_pos, tau, phi, tau_derivative_order, return_Fourier_error)

            # The corrected intensity, with its Fourier error if requested
            if return_Fourier_error:
                u, um_last, cos_last = u_star._with_last_mode(tau, phi, tau_derivative_order)
                u = u + NT_corrections[:, :, :-1]
                return jnp.squeeze(u), _Fourier_error(um_last - NT_corrections[:, :, -1], cos_last, u)
            return u_star(tau, phi, tau_derivative_order) + jnp.squeeze(NT_corrections)

    # `u_corrected` wraps `u_star`, so it needs its own copy of the attribute
    # that `_assemble_intensity_and_fluxes` attaches to `u_star`
    u_corrected.tau_arr = tau_arr
    u_corrected.__doc__ = u_star.__doc__ + (
        "With the NT corrections, the last Fourier term is less its single scattering by the delta-M phase function,\n"
        "        which the corrections make exact, and is relative to the corrected intensity: it is the relative change of\n"
        "        the intensity from solving the last Fourier mode.\n        "
    )

    return u_corrected


@partial(jax.jit, static_argnames=("tau_derivative_order", "IMS_cor", "NLayers", "NLeg_all", "NLeg", "NFourier", "Fourier_error"))
def _NT_corrections_kernel(
    static, mu_pos, abs_mu_neg, tau, l, scaled_tau, phi, *, tau_derivative_order, IMS_cor, NLayers, NLeg_all, NLeg, NFourier,
    Fourier_error,
):
    """The computation of `_NT_corrections_at` (in `_NT_corrections`), given its quantities `static` which are
    independent of the evaluation points."""
    Nmu_pos = mu_pos.size
    Nmu = Nmu_pos + abs_mu_neg.size
    Nphi = phi.size
    scaled_tau_arr_with_0, scaled_mu0_arr = static["scaled_tau_arr_with_0"], static["scaled_mu0_arr"]
    scaled_slant_tau_arr_with_0, scale_tau = static["scaled_slant_tau_arr_with_0"], static["scale_tau"]

    # Transmittance of the direct beam in the delta-scaled atmosphere (refer to section 4.2 for its
    # pseudo-spherical form); (Ntau,)
    beam = jnp.exp(
        -(scaled_slant_tau_arr_with_0[l] + (scaled_tau - scaled_tau_arr_with_0[l]) / scaled_mu0_arr[l])
    )

    # The scattering angle cosines are shared by the TMS and IMS corrections, and so are the Legendre
    # polynomials at them. The IMS correction applies only to downward directions.
    nu = jnp.reshape(
        subroutines.calculate_nu(jnp.concatenate([mu_pos, -abs_mu_neg]), phi, -static["mu0"], static["phi0"]),
        Nmu * Nphi,
    )
    P = _legendre_p_all(NLeg_all - 1, nu)                                 # (NLeg_all, Nmu * Nphi)

    # TMS correction for the intensity (see section 3.7.1), with the Fourier modes of the delta-M single scattering from
    # `NFourier` on added back and, for the Fourier error, mode `NFourier - 1` as one more `phi` column without its cosine
    mathscr_B_series = jnp.moveaxis(jnp.reshape(static["TMS_Leg_coeffs"] @ P, (NLayers, Nmu, Nphi)), 0, 1)
    if NLeg > NFourier or Fourier_error:
        asso_leg = _asso_leg_table_by_offset(jnp.concatenate([mu_pos, -abs_mu_neg]), NLeg, NLeg)[NFourier - 1 :]
        modes_B = jnp.einsum("klr, krm -> mlk", static["TMS_mode_coeffs"], asso_leg)   # (Nmu, NLayers, Nmodes)
        cosines = jnp.cos(np.arange(NFourier, NLeg)[:, None] * (static["phi0"] - phi)[None, :])
        mathscr_B_series = mathscr_B_series + modes_B[:, :, 1:] @ cosines
        if Fourier_error:
            mathscr_B_series = jnp.concatenate([mathscr_B_series, modes_B[:, :, :1]], axis=2)
    NT_corrections = _TMS_correction(
        mu_pos, abs_mu_neg,
        mathscr_B_series,
        l, scaled_tau,
        scaled_mu0_arr, beam,
        static["scaled_thickness_arr"],
        scaled_tau_arr_with_0,
        scaled_slant_tau_arr_with_0, static["beam_arr_with_0"],
        NLayers,
    )
    if tau_derivative_order != 0:
        # The TMS correction solves the transfer equation along each `mu` with the source function `mathscr_B`
        # (without its factor that depends on `mu`) times the transmittance of the beam, i.e.
        # mu d(correction)/dt = correction - source function, t being the delta-scaled tau. Hence
        # the integral of the correction is mu * correction plus the integral of the source function
        mu = jnp.concatenate([mu_pos, -abs_mu_neg])[:, None, None]
        source = mathscr_B_series[:, l, :] * beam[None, :, None]
        if tau_derivative_order == 1:
            NT_corrections = (NT_corrections - source) * (scale_tau[l][None, :, None] / mu)
        else:
            NT_corrections = (
                mu * NT_corrections - scaled_mu0_arr[l][None, :, None] * source
            ) / scale_tau[l][None, :, None]

    # IMS correction for the intensity (see section 3.7.2); it applies only to downward directions. The series of every
    # layer boundary are evaluated, of which each evaluation point uses those of the boundaries of its layer.
    if IMS_cor:
        IMS_series = static["IMS_Leg_coeffs"] @ P[:, Nmu_pos * Nphi :]
        NT_corrections = NT_corrections.at[Nmu_pos:, :, :Nphi].add(-_IMS_correction(
            abs_mu_neg,
            jnp.reshape(IMS_series, (NLayers + 1, Nmu - Nmu_pos, Nphi)),
            tau, l,
            tau_derivative_order,
            static["scaled_mu0"], static["tau_arr_with_0"],
        ))

    return NT_corrections


############################################### NT-correction helper functions ###############################################

def _TMS_upward_statics(M_inv_pos, scaled_thickness_arr, scaled_mu0_arr, beam_arr_with_0):
    """The per-layer factors (`decay`, `coef`), each of shape (Npos, NLayers), of the contributions from the LAYERS
    BELOW to the TMS correction at the upward `mu` values with reciprocals `M_inv_pos` (Npos,), which
    `_TMS_correction` accumulates across layers (refer to section 3.7.1 of the Comprehensive Documentation).
    They are independent of `tau` and `phi`; inside the jitted kernel those at the quadrature nodes are compiled once.
    """
    # Transmittance of each layer along each `mu` and the square-bracketed difference of exponentials
    # of the contribution of each layer, referenced to its top
    delta = scaled_thickness_arr[None, :] * M_inv_pos[:, None]                      # (Npos, NLayers)
    decay = jnp.exp(-delta)
    coef = -jnp.expm1(-(delta + (scaled_thickness_arr / scaled_mu0_arr)[None, :])) * beam_arr_with_0[:-1][None, :]
    return decay, coef


def _TMS_downward_statics(M_inv_neg, scaled_thickness_arr, scaled_mu0_arr, beam_arr_with_0):
    """The per-layer factors (`decay`, `coef`), each of shape (Nneg, NLayers), of the contributions from the LAYERS
    ABOVE to the TMS correction at the downward `mu` values with absolute reciprocals `M_inv_neg` (Nneg,), which
    `_TMS_correction` accumulates across layers (refer to section 3.7.1 of the Comprehensive Documentation).
    They are independent of `tau` and `phi`; inside the jitted kernel those at the quadrature nodes are compiled once.
    """
    # Transmittance of each layer along each `mu` and the square-bracketed difference of exponentials of the
    # contribution of each layer, referenced to its bottom, with the beam factor of `mathscr_B` folded in
    # (see `_TMS_correction`): `delta` times phi1(-|w|), which is exact at w = 0, times the larger exponential
    delta = scaled_thickness_arr[None, :] * M_inv_neg[:, None]                      # (Nneg, NLayers)
    decay = jnp.exp(-delta)
    w = delta - (scaled_thickness_arr / scaled_mu0_arr)[None, :]                    # (Nneg, NLayers)
    phi1 = exprel(-jnp.abs(w))    # phi1(-|w|)
    coef = delta * phi1 * jnp.where(w >= 0, beam_arr_with_0[1:][None, :], decay * beam_arr_with_0[:-1][None, :])
    return decay, coef


def _TMS_correction(
    mu_pos, abs_mu_neg,             # Positive-hemisphere `mu` values; absolute values of negative-hemisphere `mu`
    mathscr_B_series,               # `mathscr_B` of each layer without its factor that depends on `mu` (positive-hemisphere rows first)
    l, scaled_tau,                  # Layer indices and delta-scaled optical depths of the evaluation points
    scaled_mu0_arr,                 # Cosine of the direct beam in each delta-scaled layer
    beam,                           # Transmittance of the delta-scaled direct beam at the evaluation points
    scaled_thickness_arr,           # Delta-scaled thickness of each layer
    scaled_tau_arr_with_0,          # Delta-scaled lower boundary of layers with 0 inserted in front
    scaled_slant_tau_arr_with_0,    # Slant optical depth of the direct beam at each delta-scaled layer boundary
    beam_arr_with_0,                # exp(-scaled_slant_tau_arr_with_0)
    NLayers,                        # Number of layers
):
    """TMS correction to the intensity at arbitrary `mu` evaluation points.
    Its `tau`-derivative and antiderivative are obtained from it in `_NT_corrections_kernel`.
    Refer to section 3.7.1 of the Comprehensive Documentation.
    Returns an array of shape (Npos + Nneg, Ntau, Nphi) with the positive-hemisphere rows first.
    The contributions from the layers below (upward `mu`) or above (downward `mu`) the layer of each `tau` are
    accumulated over every layer by one `lax.scan` (PythonicDISORT also sums them directly when `tau` lies in at most
    two layers; the sum is the same).

    Arguments of _TMS_correction
    |          Variable            |          Type / Shape           |
    | ---------------------------- | ------------------------------- |
    | `mu_pos`                     | `Npos`                          |
    | `abs_mu_neg`                 | `Nneg`                          |
    | `mathscr_B_series`           | `(Npos + Nneg) x NLayers x Nphi`|
    | `l`                          | `Ntau`                          |
    | `scaled_tau`                 | `Ntau`                          |
    | `scaled_mu0_arr`             | `NLayers`                       |
    | `beam`                       | `Ntau`                          |
    | `scaled_thickness_arr`       | `NLayers`                       |
    | `scaled_tau_arr_with_0`      | `NLayers + 1`                   |
    | `scaled_slant_tau_arr_with_0`| `NLayers + 1`                   |
    | `beam_arr_with_0`            | `NLayers + 1`                   |
    """
    Nmu_pos = mu_pos.size
    Nmu_neg = abs_mu_neg.size

    scaled_tau_arr_l = scaled_tau_arr_with_0[l + 1]
    scaled_tau_arr_lm1 = scaled_tau_arr_with_0[l]
    mu0_l = scaled_mu0_arr[l]                                           # Beam cosine in the layer of each `tau`; (Ntau,)

    solutions = []

    # Upward `mu`
    # --------------------------------------------------------------------------------------------------------------------------
    if Nmu_pos > 0:
        Bpos = (
            scaled_mu0_arr[None, :] / (scaled_mu0_arr[None, :] + mu_pos[:, None])
        )[:, :, None] * mathscr_B_series[:Nmu_pos]                      # mathscr_B; (Npos, NLayers, Nphi)

        # The square-bracketed differences of exponentials for the layer containing each `tau`
        TMS_correction_pos = beam[None, :] - jnp.exp(
            (scaled_tau - scaled_tau_arr_l)[None, :] / mu_pos[:, None]
            - scaled_slant_tau_arr_with_0[l + 1][None, :]
        )

        # Contribution from the layer containing each `tau`
        sol_pos = Bpos[:, l, :] * TMS_correction_pos[:, :, None]        # (Npos, Ntau, Nphi)

        # Contributions from the layers below
        if NLayers > 1:
            M_inv_pos = 1 / mu_pos
            decay_pos, coef_pos = _TMS_upward_statics(M_inv_pos, scaled_thickness_arr, scaled_mu0_arr, beam_arr_with_0)

            # Acc_r is the contribution of the layers below layer r, referenced to the bottom of layer r:
            # Acc_{r-1} = coef_pos[:, r] * Bpos[:, r, :] + decay_pos[:, r] * Acc_r, Acc_{NLayers-1} = 0
            def accumulate(Acc_r, r_terms):
                coef_r, decay_r, B_r = r_terms
                Acc_rm1 = coef_r[:, None] * B_r + decay_r[:, None] * Acc_r
                return Acc_rm1, Acc_rm1

            _, Acc_pos = lax.scan(
                accumulate,
                jnp.zeros((Nmu_pos, mathscr_B_series.shape[-1])),
                (coef_pos.T[1:], decay_pos.T[1:], jnp.moveaxis(Bpos, 1, 0)[1:]),
                reverse=True,
            )                                                           # Acc_0, ..., Acc_{NLayers-2}
            Acc_pos = jnp.concatenate([Acc_pos, jnp.zeros((1,) + Acc_pos.shape[1:])], axis=0)

            # Transmit from the bottom of the layer containing `tau` to `tau`
            expfac_pos = jnp.exp(M_inv_pos[:, None] * (scaled_tau - scaled_tau_arr_l)[None, :])  # (Npos, Ntau)
            sol_pos = sol_pos + jnp.moveaxis(Acc_pos[l], 0, 1) * expfac_pos[:, :, None]          # (Npos, Ntau, Nphi)

        solutions.append(sol_pos)
    # --------------------------------------------------------------------------------------------------------------------------

    # Downward `mu`
    # --------------------------------------------------------------------------------------------------------------------------
    if Nmu_neg > 0:
        # For downward `mu` the beam factor mu0 / (mu0 - |mu|) of `mathscr_B` is singular where
        # |mu| equals the beam cosine of the layer and is instead folded into the square-bracketed differences of
        # exponentials (below and in `_TMS_downward_statics`)
        Bneg = mathscr_B_series[Nmu_pos:]                                   # (Nneg, NLayers, Nphi)

        # The square-bracketed differences of exponentials for the layer containing each `tau`: the path along `mu`
        # times phi1(-|w|), which is exact at w = 0, times the larger exponential
        Delta = scaled_tau - scaled_tau_arr_lm1                             # (Ntau,)
        w = Delta[None, :] * (1 / abs_mu_neg[:, None] - 1 / mu0_l[None, :])  # (Nneg, Ntau)
        phi1 = exprel(-jnp.abs(w))    # phi1(-|w|)
        TMS_correction_neg = (Delta[None, :] / abs_mu_neg[:, None]) * phi1 * jnp.where(
            w >= 0,
            beam[None, :],
            jnp.exp(
                (scaled_tau_arr_lm1 - scaled_tau)[None, :] / abs_mu_neg[:, None]
                - scaled_slant_tau_arr_with_0[l][None, :]
            ),
        )

        # Contribution from the layer containing each `tau`
        sol_neg = Bneg[:, l, :] * TMS_correction_neg[:, :, None]            # (Nneg, Ntau, Nphi)

        # Contributions from the layers above
        if NLayers > 1:
            M_inv_neg = 1 / abs_mu_neg
            decay_neg, coef_neg = _TMS_downward_statics(M_inv_neg, scaled_thickness_arr, scaled_mu0_arr, beam_arr_with_0)

            # Acc_r is the contribution of the layers above layer r, referenced to the top of layer r:
            # Acc_{r+1} = coef_neg[:, r] * Bneg[:, r, :] + decay_neg[:, r] * Acc_r, Acc_0 = 0
            def accumulate(Acc_r, r_terms):
                coef_r, decay_r, B_r = r_terms
                Acc_rp1 = coef_r[:, None] * B_r + decay_r[:, None] * Acc_r
                return Acc_rp1, Acc_rp1

            _, Acc_neg = lax.scan(
                accumulate,
                jnp.zeros((Nmu_neg, mathscr_B_series.shape[-1])),
                (coef_neg.T[:-1], decay_neg.T[:-1], jnp.moveaxis(Bneg, 1, 0)[:-1]),
            )                                                               # Acc_1, ..., Acc_{NLayers-1}
            Acc_neg = jnp.concatenate([jnp.zeros((1,) + Acc_neg.shape[1:]), Acc_neg], axis=0)

            # Transmit from the top of the layer containing `tau` to `tau`
            expfac_neg = jnp.exp(M_inv_neg[:, None] * (scaled_tau_arr_lm1 - scaled_tau)[None, :])  # (Nneg, Ntau)
            sol_neg = sol_neg + jnp.moveaxis(Acc_neg[l], 0, 1) * expfac_neg[:, :, None]            # (Nneg, Ntau, Nphi)

        solutions.append(sol_neg)
    # --------------------------------------------------------------------------------------------------------------------------

    if len(solutions) == 0:
        return jnp.zeros((0, l.size, mathscr_B_series.shape[-1]))
    return jnp.concatenate(solutions, axis=0)


# 17 coefficients of the Taylor series of phi2(z) = (e^z - 1 - z)/z^2 = sum_k z^k / (k + 2)!,
# in floating point because the factorials overflow 32-bit integers
_PHI2_TAYLOR_COEFFS = 1.0 / np.cumprod(np.arange(2.0, 19.0))
def _IMS_correction(
    abs_mu_neg,                     # Absolute values of negative-hemisphere `mu`
    IMS_series,                     # Scalar factor times the square-bracketed Legendre series, for each layer boundary
    tau,                            # Optical depths of the evaluation points (NOT delta-scaled)
    l,                              # Atmospheric layer indices of the evaluation points
    tau_derivative_order,           # Order of the derivative with respect to tau (an antiderivative if -1)
    scaled_mu0,                     # mu0' at each layer boundary
    tau_arr_with_0,                 # Lower boundary of layers with 0 inserted in front
):
    """IMS correction to the intensity at arbitrary downward `mu` evaluation points.
    Refer to section 3.7.2 of the Comprehensive Documentation.
    Returns an array of shape (Nneg, Ntau, Nphi).
    This function is private and should be called only through the closures that `_NT_corrections` creates.
    The boundary statics are indexed 0, ..., NLayers where set 0 (top of atmosphere)
    equals set 1. Layers are 0-indexed, so layer `l` is layer l + 1 of section 3.7.2
    and its correction interpolates between the boundary sets `l` and `l + 1`.

    Arguments of _IMS_correction
    |          Variable            |          Type / Shape        |
    | ---------------------------- | ---------------------------- |
    | `abs_mu_neg`                 | `Nneg`                       |
    | `IMS_series`                 | `(NLayers + 1) x Nneg x Nphi`|
    | `tau`                        | `Ntau`                       |
    | `l`                          | `Ntau`                       |
    | `tau_derivative_order`       | scalar                       |
    | `scaled_mu0`                 | `NLayers + 1`                |
    | `tau_arr_with_0`             | `NLayers + 1`                |
    """
    exp_tau_mu = jnp.exp(-tau[None, :] / abs_mu_neg[:, None])           # (Nneg, Ntau)

    def chi_kernels(smu0):
        """The `tau`-derivatives of chi of orders `tau_derivative_order` and `tau_derivative_order - 1`
        (antiderivatives if negative), each of shape (Nneg, Ntau), for the `scaled_mu0` value `smu0` (Ntau,)
        of each evaluation point. The latter is only required to interpolate a derivative or an
        antiderivative and is zero if `tau_derivative_order` is 0. Near the removable singularity at
        mu = smu0 (|z| < 1) chi is evaluated through phi2(z), and phi2 through its Taylor series."""
        x = 1 / abs_mu_neg[:, None] - 1 / smu0[None, :]                 # (Nneg, Ntau)
        z = -tau[None, :] * x
        near_singularity = jnp.abs(z) < _IMS_TAYLOR_RADIUS
        x_safe = jnp.where(near_singularity | (x == 0.0), 1.0, x)
        z_near = jnp.where(near_singularity, z, 0.0)
        exp_tau_smu0 = jnp.exp(-tau / smu0)[None, :]
        phi2 = _PHI2_TAYLOR_COEFFS[-1]
        for c in _PHI2_TAYLOR_COEFFS[-2::-1]:                           # Horner evaluation
            phi2 = phi2 * z_near + c

        chi = jnp.where(
            near_singularity,
            tau[None, :] ** 2 * exp_tau_smu0 * phi2 / (abs_mu_neg[:, None] * smu0[None, :]),
            (
                (tau[None, :] - 1 / x_safe) * exp_tau_smu0 + exp_tau_mu / x_safe
            ) / (abs_mu_neg[:, None] * smu0[None, :] * x_safe),
        )
        if tau_derivative_order == 0:
            return chi, jnp.zeros_like(chi)
        # chi solves the transfer equation |mu| d(chi)/d(tau) = tau exp(-tau / smu0) / smu0 - chi
        if tau_derivative_order == 1:
            return (tau[None, :] * exp_tau_smu0 / smu0[None, :] - chi) / abs_mu_neg[:, None], chi
        chi_anti = -abs_mu_neg[:, None] * chi - (smu0 + tau)[None, :] * exp_tau_smu0
        chichi_anti = (smu0 * (tau + 2 * smu0))[None, :] * exp_tau_smu0 - abs_mu_neg[:, None] * chi_anti
        return chi_anti, chichi_anti

    # Interpolate between the correction functions of the top ("lo", set `l`) and bottom ("hi", set `l + 1`)
    # boundaries of the layer containing each `tau`; in a single-layer atmosphere the two are identical
    t0 = tau_arr_with_0[l]                                              # (Ntau,)
    thickness_l = tau_arr_with_0[l + 1] - t0                            # (Ntau,)
    w = (tau - t0) / thickness_l                                        # (Ntau,)

    # The scalar factor times the square-bracketed Legendre series (DISORT's `PSPIKE`) of the two boundary sets
    scalP_lo = jnp.moveaxis(IMS_series[l], 0, 1)                        # (Nneg, Ntau, Nphi)
    scalP_hi = jnp.moveaxis(IMS_series[l + 1], 0, 1)                    # (Nneg, Ntau, Nphi)

    # The derivative (antiderivative) of the interpolated correction is the interpolated derivative (antiderivative)
    # plus (minus) the difference of the boundary correction functions of one order lower divided by the layer
    # thickness (refer to section 3.7.2)
    y_lo, y_lo_lower = (scalP_lo * kernel[:, :, None] for kernel in chi_kernels(scaled_mu0[l]))
    y_hi, y_hi_lower = (scalP_hi * kernel[:, :, None] for kernel in chi_kernels(scaled_mu0[l + 1]))
    return (
        y_lo
        + w[None, :, None] * (y_hi - y_lo)
        + tau_derivative_order * (y_hi_lower - y_lo_lower) / thickness_l[None, :, None]
    )

##############################################################################################################################
