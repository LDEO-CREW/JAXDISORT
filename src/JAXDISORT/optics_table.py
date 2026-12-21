"""Mie optics of water clouds: the table r_e -> (omega, phase function Legendre coefficients) per band
(`docs/RETRIEVAL.md`, section Forward).

The table is built once, offline, with miepython over a gamma size distribution and cached on disk; the forward
model reads it through the differentiable linear interpolation `table_lookup`, so derivatives never pass through
the Mie computation.
"""
from pathlib import Path

import numpy as np
import scipy.special

import jax.numpy as jnp

_TABLE_RI = np.genfromtxt(Path(__file__).resolve().parent / "data" / "segelstein81_index.csv", delimiter=",",
                          skip_header=1)
_WL, _N, _K = _TABLE_RI[:, 0], _TABLE_RI[:, 1], _TABLE_RI[:, 2]  # um, n, k (> 0)


def water_refractive_index(wavelength):
    """Liquid water ``(m_real, m_imag)`` at ``wavelength`` (um) from Segelstein (1981), interpolated linearly;
    ``m_imag`` is negative (miepython's sign convention)."""
    wl = float(wavelength)
    if wl < _WL[0] or wl > _WL[-1]:
        raise ValueError(f"wavelength {wl} um outside [{_WL[0]}, {_WL[-1]}] um")
    return float(np.interp(wl, _WL, _N)), -float(np.interp(wl, _WL, _K))


def _legendre_precompute(max_nstop, NLeg, n_gl):
    """The Mie angular functions pi_n and tau_n and the Legendre polynomials on ``n_gl`` Gauss-Legendre nodes, which
    project the phase function onto its first ``NLeg`` Legendre coefficients."""
    mu, w = np.polynomial.legendre.leggauss(n_gl)
    pi_mat = np.zeros((n_gl, max_nstop))
    tau_mat = np.zeros((n_gl, max_nstop))
    pi_mat[:, 0] = 1.0                                       # pi_1
    pi_nm2 = np.zeros(n_gl)                                  # pi_0
    for n in range(1, max_nstop + 1):
        k = n - 1
        tau_mat[:, k] = n * mu * pi_mat[:, k] - (n + 1) * pi_nm2
        if n < max_nstop:
            pi_mat[:, n] = ((2 * n + 1) * mu * pi_mat[:, k] - (n + 1) * pi_nm2) / n
        pi_nm2 = pi_mat[:, k].copy()
    Pl_mat = np.empty((NLeg, n_gl))
    for ell in range(NLeg):
        Pl_mat[ell, :] = scipy.special.eval_legendre(ell, mu)
    n = np.arange(1, max_nstop + 1, dtype=float)
    return dict(pi_mat=pi_mat, tau_mat=tau_mat, Pl_mat=Pl_mat, w_gl=w, scale=(2.0 * n + 1.0) / ((n + 1.0) * n),
                cn=(2.0 * n + 1.0), max_nstop=max_nstop)


def _gamma_weights(r_eff, v_eff, r):
    """Hansen & Travis (1974) gamma size distribution n(r) of effective radius ``r_eff`` and variance ``v_eff``,
    normalized to unit area."""
    alpha = 1.0 / v_eff - 3.0
    b = (alpha + 3.0) / r_eff
    log_N = (alpha + 1.0) * np.log(b) - scipy.special.gammaln(alpha + 1.0)
    return np.exp(log_N + alpha * np.log(r) - b * r)


def _mie_radius_block(m, x, pc):
    """Q_ext, Q_sca and the phase function Legendre coefficients of spheres of refractive index ``m`` at the size
    parameters ``x``, with the Mie series truncated at ``pc['max_nstop']`` terms."""
    import miepython as mp

    M = pc["max_nstop"]
    A = np.zeros((x.size, M), complex)
    B = np.zeros((x.size, M), complex)
    for i, xi in enumerate(x):
        a, b = mp.an_bn(m, float(xi), 0)
        ns = min(a.shape[0], M)
        A[i, :ns] = a[:ns]
        B[i, :ns] = b[:ns]
    x2 = x ** 2
    qext = 2.0 / x2 * ((A.real + B.real) @ pc["cn"])
    qsca = 2.0 / x2 * ((np.abs(A) ** 2 + np.abs(B) ** 2) @ pc["cn"])
    sa, sb = A * pc["scale"], B * pc["scale"]
    S1 = sa @ pc["pi_mat"].T + sb @ pc["tau_mat"].T                 # Amplitude functions at the nodes; (Nx, n_gl)
    S2 = sa @ pc["tau_mat"].T + sb @ pc["pi_mat"].T
    P = 2.0 * (np.abs(S1) ** 2 + np.abs(S2) ** 2) / (x2[:, None] * qsca[:, None])
    return qext, qsca, 0.5 * (pc["w_gl"] * P) @ pc["Pl_mat"].T     # chi_l = 1/2 int P P_l dmu; (Nx, NLeg)


def build_re_table(wavelengths, re_min, re_max, n_re, v_eff, *, n_radii, NLeg, n_gl):
    """The table of the single-scattering albedo and the first ``NLeg`` phase function Legendre coefficients of water
    clouds per band (``wavelengths``, um) on ``n_re`` effective radii from ``re_min`` to ``re_max`` (um), averaged over
    the gamma size distribution of variance ``v_eff``.

    The size distribution is integrated on one radius grid, ``n_radii`` points up to ``3 re_max``, shared by every r_e:
    the quadrature error then varies smoothly with r_e, and so do the derivatives of the optics. The Mie series is
    truncated at Wiscombe's order for the largest size parameter. ``n_gl`` Gauss-Legendre nodes project the phase
    function; they must be at least about 2.35 ``NLeg``.
    """
    wavelengths = np.atleast_1d(np.asarray(wavelengths, float))
    re_grid = np.linspace(re_min, re_max, n_re)
    x_max = 2.0 * np.pi * (3.0 * re_max) / float(wavelengths.min())
    max_nstop = int(np.floor(x_max + 4.05 * x_max ** (1.0 / 3.0) + 2.0)) + 5
    pc = _legendre_precompute(max_nstop, int(NLeg), int(n_gl))
    omega = np.empty((wavelengths.size, n_re))
    leg = np.empty((wavelengths.size, n_re, NLeg))
    r = np.linspace(1e-3, 3.0 * float(re_max), n_radii)
    for wi, lam in enumerate(wavelengths):
        m_real, m_imag = water_refractive_index(float(lam))
        qe, qs, chi = _mie_radius_block(complex(m_real, m_imag), 2.0 * np.pi * r / float(lam), pc)
        for ri, re in enumerate(re_grid):
            w = _gamma_weights(float(re), v_eff, r) * r ** 2
            omega[wi, ri] = np.trapezoid(qs * w, r) / np.trapezoid(qe * w, r)
            leg[wi, ri] = np.trapezoid((qs * w)[:, None] * chi, r, axis=0) / np.trapezoid(qs * w, r)
    return dict(wavelengths=wavelengths, re_min=float(re_min), re_max=float(re_max), n_re=int(n_re),
                dr=float((re_max - re_min) / (n_re - 1)), v_eff=float(v_eff), NLeg=int(NLeg), n_radii=int(n_radii),
                omega=omega, leg=leg)


def table_lookup(omega_grid, leg_grid, re_min, dr, r_e):
    """The single-scattering albedo and phase function Legendre coefficients at ``r_e`` (any shape) by linear
    interpolation of one band's table (``omega_grid`` (n_re,), ``leg_grid`` (n_re, NLeg)), differentiable in ``r_e``.
    ``r_e`` outside the table is clamped to its ends."""
    n_re = omega_grid.shape[0]
    idx = jnp.clip((r_e - re_min) / dr, 0.0, n_re - 1.0)
    i0 = jnp.clip(jnp.floor(idx).astype(jnp.int32), 0, n_re - 2)
    frac = idx - i0
    omega = jnp.take(omega_grid, i0, axis=0) * (1.0 - frac) + jnp.take(omega_grid, i0 + 1, axis=0) * frac
    leg = jnp.take(leg_grid, i0, axis=0) * (1.0 - frac[..., None]) + jnp.take(leg_grid, i0 + 1, axis=0) * frac[..., None]
    return omega, leg


def _signature(wavelengths, re_min, re_max, n_re, v_eff, NLeg, n_radii):
    wl = ",".join(f"{w:.4f}" for w in np.atleast_1d(wavelengths))
    return f"wl=[{wl}] re=[{re_min},{re_max}]/{n_re} veff={v_eff} NLeg={NLeg} quad=fixed/{int(n_radii)}"


def save_table(table, path):
    """Writes a table to ``path`` (.npz) with its recipe's signature."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, signature=_signature(table["wavelengths"], table["re_min"], table["re_max"], table["n_re"],
                                        table["v_eff"], table["NLeg"], table["n_radii"]),
             **{k: table[k] for k in ("wavelengths", "re_min", "re_max", "n_re", "dr", "v_eff", "NLeg", "omega", "leg")})


def load_table(path):
    """Reads a table written by `save_table`."""
    z = np.load(Path(path))
    return {k: (z[k].item() if z[k].ndim == 0 else z[k])
            for k in ("signature", "wavelengths", "re_min", "re_max", "n_re", "dr", "v_eff", "NLeg", "omega", "leg")}


def build_or_load_table(wavelengths, re_min, re_max, n_re, v_eff, *, cache_path, n_radii, NLeg, n_gl):
    """The table at ``cache_path`` if it holds this recipe, else built (`build_re_table`) and written there. A file
    holding another recipe is never overwritten: that raises."""
    cache_path = Path(cache_path)
    want = _signature(wavelengths, re_min, re_max, n_re, v_eff, NLeg, n_radii)
    if cache_path.exists():
        table = load_table(cache_path)
        if str(table["signature"]) != want:
            raise ValueError(f"optics table {cache_path} holds another recipe:\n  have: {table['signature']}\n"
                             f"  want: {want}")
        return table
    table = build_re_table(wavelengths, re_min, re_max, n_re, v_eff, n_radii=n_radii, NLeg=NLeg, n_gl=n_gl)
    save_table(table, cache_path)
    return load_table(cache_path)
