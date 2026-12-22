"""Optimal-estimation retrieval of cloud droplet effective-radius profiles r_e(tau) from multi-band, multi-angle
reflectances at the top of the atmosphere (`docs/RETRIEVAL.md`).

The forward model is `RetrievalForward` (discrete ordinates by `jaxdisort`, with the layering of `layers`); the
estimation, node selection and posterior diagnostics are NumPy on the host.
"""
import os
import tempfile
from dataclasses import dataclass, field
from math import pi

import numpy as np
import jax
import jax.numpy as jnp

from JAXDISORT import layers
from JAXDISORT.jaxdisort import jaxdisort
from JAXDISORT.layers import RES_A, RES_B
from JAXDISORT.optics_table import table_lookup


# ============================================================================
# 1. The forward model (sections State and Forward)
# ============================================================================
class RetrievalForward:
    """The reflectances of every band at every view as a function of the retrieval state, and their Jacobians.

    The state (natural logarithms) is ``x = [ln r_e(s_nodes), ln r_base, ln tau_bot]``: r_e at the nodes, at normalized
    depths ``s_nodes = tau / tau_bot`` from the cloud top (``s_nodes[0] = 0``), r_e at the cloud base (s = 1) and the
    cloud's optical depth. Between the knots ``[s_nodes, 1]`` the profile is r_e^5-linear, the adiabatic class. Every
    evaluation takes the layer edges ``s_edges`` in normalized depth (`choose_layering`). The observation is band-major
    over (bands, views): the bidirectional reflectance pi I / (mu0 I0) at the top, by `jaxdisort` with delta-M scaling
    and the NT corrections over a Lambertian surface. The optics tables are traced arguments of the compiled functions,
    so that they are not compiled in as constants.

    Parameters
    ----------
    table : dict
        Optics table (`optics_table.load_table`), its rows the bands of the observation.
    NQuad, NFourier : int
        Streams and Fourier modes.
    mu0, I0, phi0 : float
        The beam.
    view_mu, view_phi : array
        The views, paired.
    albedo : float
        Lambertian surface albedo.
    re_bounds, tau_bounds : (float, float)
        Bounds of the state, in um and in optical depth; ``re_bounds`` should not exceed the table's support.
    n_gauss : int
        The points per layer at which its optics are averaged.
    band_batch : int
        Bands computed at once (`jax.lax.map`).
    correction : (int, int) or None
        ``(NQuad_lo, k)``: add the layering correction of an ``NQuad_lo``-stream model, its reflectances on the layers
        halved ``k`` times less those on the layers (section Forward).
    """

    def __init__(self, table, *, NQuad, NFourier, mu0, I0, phi0, view_mu, view_phi, albedo, re_bounds, tau_bounds,
                 n_gauss, band_batch, correction):
        self.beam, self.albedo, self.correction = (mu0, I0, phi0), albedo, correction
        self.NQuad, self.NFourier = NQuad, NFourier
        # `jaxdisort`'s intensity is evaluated on the outer product of mu and phi: the views' distinct azimuths
        self.view_mu = np.asarray(view_mu, float)
        self.view_phis, self.view_phi_index = np.unique(np.asarray(view_phi, float), return_inverse=True)
        self.n_bands = np.shape(table["omega"])[0]
        self.n_view = len(view_mu)
        self.m = self.n_bands * self.n_view
        self.log_bounds = np.log([re_bounds, tau_bounds])
        self.xi, self.w = layers.gauss_points(n_gauss)
        self.band_batch = band_batch
        self._re_min, self._dr = float(table["re_min"]), float(table["dr"])
        self._omega, self._leg = jnp.asarray(table["omega"]), jnp.asarray(table["leg"])
        self.reset_jits()

    def reset_jits(self):
        self._fwd_jit = self._jac_jit = self._pool_jit = None

    def release_compiled(self):
        """Drops the compiled functions and the machine code JAX holds for them, for the whole process, and returns
        the freed heap to the system. A process may hold only ``vm.max_map_count`` memory mappings (65530 on Linux by
        default), a few dozen compiles of this model; past that compilation fails whatever the free memory."""
        import gc
        import ctypes
        self.reset_jits()
        jax.clear_caches()
        gc.collect()
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass

    # -- the state --------------------------------------------------------------------------------------------------
    def split(self, x, k):
        """``(r_nodes, r_base, tau_bot)`` of the log state ``x`` with ``k`` nodes, physical."""
        x = jnp.exp(jnp.asarray(x, float))
        return x[:k], x[k], x[k + 1]

    def clamp(self, x, k):
        """The log state ``x`` (``k`` nodes) projected onto the bounds."""
        x = np.asarray(x, float).copy()
        x[:k + 1] = np.clip(x[:k + 1], *self.log_bounds[0])
        x[k + 1] = np.clip(x[k + 1], *self.log_bounds[1])
        return x

    def _knots_vals(self, x, s_nodes):
        r_nodes, r_base, tau_bot = self.split(x, np.shape(s_nodes)[0])
        return jnp.append(jnp.asarray(s_nodes, float), 1.0), jnp.append(r_nodes, r_base), tau_bot

    def profile(self, x, s_nodes, tau):
        """r_e at the optical depths ``tau``, as the forward model takes it."""
        s_knots, vals, tau_bot = self._knots_vals(x, s_nodes)
        return np.asarray(jnp.interp(jnp.asarray(tau, float) / tau_bot, s_knots, vals ** 5) ** 0.2)

    # -- the reflectances -------------------------------------------------------------------------------------------
    def _reflectance(self, s_knots, vals, tau_bot, s_edges, omega_tables, leg_tables):
        """Reflectances of the profile through ``(s_knots, vals)`` on the layers ``s_edges``, band-major, with the
        layering correction if any."""
        def r_e_tau(e):
            s_points = e[:-1, None] + (e[1:] - e[:-1])[:, None] * self.xi                       # (NLayers, n_gauss)
            return jnp.interp(s_points, s_knots, vals ** 5) ** 0.2, e[1:] * tau_bot

        coarse = r_e_tau(s_edges)
        if self.correction is not None:
            fine = s_edges
            for _ in range(self.correction[1]):                                                 # Every layer halved
                fine = jnp.append(jnp.stack([fine[:-1], (fine[:-1] + fine[1:]) / 2], axis=1).reshape(-1), fine[-1])
            fine = r_e_tau(fine)

        def band(tables):
            def reflectance(r_e, tau_arr, NQuad):
                omega, leg = table_lookup(tables[0], tables[1], self._re_min, self._dr, r_e)
                # Averages over the layer: the scattering-weighted moments, since every point has the same extinction
                omega_arr = omega @ self.w
                Leg_coeffs_all = jnp.einsum("lg, lgk, g -> lk", omega, leg, self.w) / omega_arr[:, None]
                # The table's moment beyond the solve can be -1e-11 where it vanishes; delta-M needs f >= 0
                f_arr = jnp.maximum(Leg_coeffs_all[:, NQuad], 0.0)
                mu0, I0, phi0 = self.beam
                u = jaxdisort(tau_arr, omega_arr, Leg_coeffs_all, mu0, I0, phi0, NQuad, f_arr=f_arr, NT_cor=True,
                              BDRF=[self.albedo], interpolate_mu=True, NFourier=min(self.NFourier, NQuad))[-1]
                I = jnp.reshape(u(self.view_mu, 0.0, self.view_phis), (self.n_view, -1))
                return pi / (mu0 * I0) * I[np.arange(self.n_view), self.view_phi_index]

            y = reflectance(*coarse, self.NQuad)
            if self.correction is None:
                return y
            N_lo = self.correction[0]
            return y + reflectance(*fine, N_lo) - reflectance(*coarse, N_lo)

        return jax.lax.map(band, (omega_tables, leg_tables), batch_size=self.band_batch).reshape(-1)

    def _forward_raw(self, x, s_nodes, s_edges, omega_tables, leg_tables):
        s_knots, vals, tau_bot = self._knots_vals(x, s_nodes)
        return self._reflectance(s_knots, vals, tau_bot, s_edges, omega_tables, leg_tables)

    def forward(self, x, s_nodes, s_edges):
        """The reflectances at the log state ``x`` on the grid ``s_nodes`` and the layer edges ``s_edges``."""
        if self._fwd_jit is None:
            self._fwd_jit = jax.jit(self._forward_raw)
        return self._fwd_jit(jnp.asarray(x, float), jnp.asarray(s_nodes, float), jnp.asarray(s_edges), self._omega,
                             self._leg)

    def jacobian(self, x, s_nodes, s_edges):
        """d forward / d x (m x p), in forward mode."""
        if self._jac_jit is None:
            self._jac_jit = jax.jit(jax.jacfwd(self._forward_raw))
        return self._jac_jit(jnp.asarray(x, float), jnp.asarray(s_nodes, float), jnp.asarray(s_edges), self._omega,
                             self._leg)

    def pool_jacobian(self, re_vals, s_pool, tau_bot, s_edges, chunk=32):
        """``[d y / d r_e(s_pool), d y / d tau_bot]`` (m x (P + 1), physical units) of the profile with knots at every
        ``s_pool`` (ascending from 0 to 1) and the values ``re_vals``, on the layer edges ``s_edges``. The columns are
        computed ``chunk`` at a time: a forward-mode pass carries one tangent solve per column, so its memory grows with
        the number of columns."""
        if self._pool_jit is None:
            def columns(q, E, s_knots, s_edges, omega_tables, leg_tables):
                f = lambda v: self._reflectance(s_knots, v[:-1], v[-1], s_edges, omega_tables, leg_tables)
                return jax.vmap(lambda e: jax.jvp(f, (q,), (e,))[1])(E)
            self._pool_jit = jax.jit(columns)
        z = jnp.append(jnp.asarray(re_vals, float), tau_bot)
        s_edges = jnp.asarray(s_edges)
        n = int(z.shape[0])
        chunk = -(-n // -(-n // chunk))                                   # Equal chunks of at most `chunk` columns
        cols = []
        for i in range(0, n, chunk):
            E = np.zeros((chunk, n))                                       # The last chunk is zero-padded
            E[:min(chunk, n - i)] = np.eye(n)[i:i + chunk]
            cols.append(np.asarray(self._pool_jit(z, jnp.asarray(E), jnp.asarray(s_pool, float), s_edges, self._omega,
                                                  self._leg))[:n - i])
        return np.concatenate(cols).T


MIN_LAYERS = 8                 # the coarsest layering


def choose_layering(fwd, x, s_nodes, Se, eps):
    """The layer edges (`layers.depth_resolution_edges`) a retrieval from the log state ``x`` on the grid ``s_nodes``
    starts on and holds: the coarsest count of `layers.LADDER` (at least `MIN_LAYERS` and the knot intervals), and
    while the layering error exceeds ``eps``, the count that error predicts (`docs/RETRIEVAL.md`, section Forward)."""
    x = fwd.clamp(x, len(s_nodes))
    knots, tau_bot = np.append(s_nodes, 1.0), float(np.exp(x[-1]))
    edges = lambda n: layers.depth_resolution_edges(knots, tau_bot, n)
    n = next(m for m in layers.LADDER if m >= max(MIN_LAYERS, len(s_nodes)))
    while (err := layers.layering_error(fwd.forward(x, s_nodes, edges(n)),
                                        fwd.forward(x, s_nodes, layers.halved(edges(n))), Se)) > eps:
        n = layers.tier(n, err, eps, n + 1)
    return edges(n)


# ============================================================================
# 2. The prior (section Prior)
# ============================================================================
def _joint_prior(s_nodes, r_top, r_base, tau_bot, sigma_top, sigma_base, sigma_tau_bot, corr_length, res_tau_bot):
    """Gaussian prior on the log state over the grid ``s_nodes``: the r_e block (the nodes and the base at s = 1) has
    the adiabatic mean from ``r_top`` to ``r_base``, standard deviations linear in s from ``sigma_top`` to
    ``sigma_base`` (um) and exponential correlation of length ``corr_length`` (0: none) in s, or, given
    ``res_tau_bot``, in resolution widths u = ln(RES_A + RES_B tau) / RES_B at tau = s res_tau_bot; tau_bot is
    independent. Transformed to the log state to first order (mean ln x_a, covariance D Sa D with D = diag(1 / x_a))."""
    s = np.append(np.asarray(s_nodes, float), 1.0)
    x_a = np.append((r_base ** 5 + (r_top ** 5 - r_base ** 5) * (1.0 - s)) ** 0.2, tau_bot)
    sigma = sigma_top + (sigma_base - sigma_top) * s
    c = s if res_tau_bot is None else np.log(RES_A + RES_B * s * res_tau_bot) / RES_B
    R = np.eye(s.size) if corr_length == 0 else np.exp(-np.abs(c[:, None] - c[None, :]) / corr_length)
    Sa = np.zeros((s.size + 1, s.size + 1))
    Sa[:-1, :-1] = sigma[:, None] * sigma[None, :] * R + 1e-9 * np.eye(s.size)
    Sa[-1, -1] = sigma_tau_bot ** 2
    return np.log(x_a), Sa / np.outer(x_a, x_a)


def make_climatology_prior(s_nodes, clim, corr_length=None, res_tau_bot=None):
    """The leave-one-flight-out climatological prior (`vocals_io.vocals_climatology`) on the log state over the grid
    ``s_nodes``: means and standard deviations of r_top, r_base and tau_bot from the ensemble that excludes the
    profile's own flight. ``corr_length`` (default 0.5; 0: none) is in s, or, given ``res_tau_bot`` (the cloud's
    optical thickness), in resolution widths (`_joint_prior`). Returns ``(x_a, Sa)``."""
    return _joint_prior(s_nodes, clim["r_top_mean"], clim["r_base_mean"], clim["tau_bot_mean"], clim["r_top_std"],
                        clim["r_base_std"], clim["tau_bot_std"], 0.5 if corr_length is None else corr_length,
                        res_tau_bot)


FLAT_SIGMA = 10.0              # standard deviation of an uninformative element of the log state


def flat_prior(s_nodes, clim):
    """Uninformative on the nodes and tau_bot (standard deviation `FLAT_SIGMA` in the log state), the climatological
    prior on r_base alone: the radiances do not reach the base of a thick cloud (`docs/RETRIEVAL.md`, section Prior).
    Returns ``(x_a, Sa)``."""
    x_a, Sa = make_climatology_prior(s_nodes, clim, 0.0)
    return x_a, np.diag(np.r_[np.full(len(s_nodes), FLAT_SIGMA ** 2), Sa[-2, -2], FLAT_SIGMA ** 2])


# ============================================================================
# 3. Estimation (section Estimation)
# ============================================================================
@dataclass
class OEResult:
    x: np.ndarray              # the retrieved log state
    tau_nodes: np.ndarray      # its grid, in normalized depth
    x_a: np.ndarray            # the prior mean and covariance on that grid
    Sa: np.ndarray
    Se: np.ndarray             # the error covariance of the observation
    K: np.ndarray              # the Jacobian at x
    y: np.ndarray              # the observation and the forward at x
    Fx: np.ndarray
    s_edges: np.ndarray        # the layer edges, in normalized depth, and their layering error at x
    layering_error: float
    cost_history: list = field(default_factory=list)
    converged: bool = False

    @property
    def chi2(self):
        """The data misfit ``(y - F)^T Se^-1 (y - F)``, not divided by the number of measurements."""
        r = np.asarray(self.y, float) - np.asarray(self.Fx, float)
        return float(r @ np.linalg.solve(np.asarray(self.Se, float), r))


def _save_gn_checkpoint(path, x, lm_cur, history, it_done, converged):
    """Writes ``(x, lm_cur, history, it_done, converged)`` atomically (temporary file, then rename)."""
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)), suffix=".ckpt.tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez(f, x=np.asarray(x, float), lm_cur=float(lm_cur), history=np.asarray(history, float),
                     it_done=int(it_done), converged=bool(converged))
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def _load_gn_checkpoint(path):
    d = np.load(path)
    return (np.asarray(d["x"], float), float(d["lm_cur"]), [float(v) for v in d["history"]], int(d["it_done"]),
            bool(d["converged"]))


def _second_difference_operator(positions):
    """Second divided differences at the interior points of ascending ``positions``: an (n - 2) x n matrix."""
    t = np.asarray(positions, float)
    L = np.zeros((max(t.size - 2, 0), t.size))
    for i in range(1, t.size - 1):
        h1, h2 = t[i] - t[i - 1], t[i + 1] - t[i]
        L[i - 1, i - 1:i + 2] = [2.0 / (h1 * (h1 + h2)), -2.0 / (h1 * h2), 2.0 / (h2 * (h1 + h2))]
    return L


def _curvature_residual(xv, LW, n_profile, curvature_lambda):
    """The residual ``g`` of the curvature penalty 1/2 ||g||^2 and its Jacobian:
    ``g = sqrt(lambda) W^1/2 L2 u / mean(u)`` with ``u = r_e^5`` at the knots (the first ``n_profile`` entries of the
    log state). With the r_e^5-linear profile the second divided difference at a knot is its kink, so ``g = 0`` for
    every adiabat, whatever r_top, r_base and tau_bot (`docs/RETRIEVAL.md`, section Estimation)."""
    u = np.exp(5.0 * np.asarray(xv[:n_profile], float))
    du = 5.0 * u                                                          # du / dx
    ub = float(np.mean(u))
    c = LW @ u
    G = np.zeros((LW.shape[0], len(xv)))
    G[:, :n_profile] = np.sqrt(curvature_lambda) * (LW * du[None, :] / ub - np.outer(c, du) / (n_profile * ub ** 2))
    return np.sqrt(curvature_lambda) * c / ub, G


def _gn_inner(fwd, s_nodes, s_edges, y, x0, x_a, Sa, Se, n_iter, lm, xtol, cost_rtol, ntol, verbose, checkpoint_path,
              curvature_lambda):
    """Levenberg-Marquardt minimization of the cost on a fixed grid and layering; returns
    ``(x, K, Fx, history, converged)``.

    A step is accepted only if it lowers the cost J = 1/2 chi2 + 1/2 ||x - x_a||^2_Sa^-1 (+ the curvature penalty);
    a rejected one multiplies the damping by 2, 4, 8, ..., an accepted one eases it by Nielsen's gain-ratio rule. The
    descent is monotone, so the last iterate is the best (`docs/RETRIEVAL.md`, section Estimation). Each iterate is
    projected onto the bounds. Stops (each criterion None is off): the Newton decrement sqrt(g^T H^-1 g), the distance
    to the minimum of the quadratic model in posterior standard deviations, is at most ``ntol``; no step lowers J; J
    falls by less than the fraction ``cost_rtol``; the step is below ``xtol`` relative; ``n_iter`` iterations. With
    ``checkpoint_path`` each iteration is saved, and an existing checkpoint resumes the run (a converged one only
    recomputes F and K at its state).
    """
    import time
    from scipy.linalg import solve
    k = len(s_nodes)
    Se_inv, Sa_inv = np.linalg.inv(Se), np.linalg.inv(Sa)
    curv = None
    if curvature_lambda > 0 and k > 1:
        s_profile = np.append(np.asarray(s_nodes, float), 1.0)
        L2 = _second_difference_operator(s_profile)
        LW = np.sqrt(0.5 * (s_profile[2:] - s_profile[:-2]))[:, None] * L2     # Energy weights: grid independent
        curv = lambda xv: _curvature_residual(xv, LW, s_profile.size, curvature_lambda)
    y = np.asarray(y, float)
    LM_MIN, LM_MAX, MAX_BACKTRACK = 1e-8, 1e8, 10
    t0 = time.time()

    def log(msg):
        if verbose:
            print(f"      [lm +{time.time() - t0:6.0f}s] {msg}", flush=True)

    def cost(xv, Fxv):
        r = y - np.asarray(Fxv, float)
        chi2 = float(r @ Se_inv @ r)
        J = 0.5 * chi2 + 0.5 * float((xv - x_a) @ Sa_inv @ (xv - x_a))
        if curv is not None:
            J += 0.5 * float(np.sum(curv(xv)[0] ** 2))
        return J, chi2, r

    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        x, lm_cur, history, it_done, converged = _load_gn_checkpoint(checkpoint_path)
    else:
        x, lm_cur, history, it_done, converged = x0, max(float(lm), LM_MIN), None, 0, False
    x = fwd.clamp(x, k)
    Fx = np.asarray(fwd.forward(x, s_nodes, s_edges), float)
    K = np.asarray(fwd.jacobian(x, s_nodes, s_edges), float)
    J, chi2, r = cost(x, Fx)
    history = [J] if history is None else history
    log(f"start at iteration {it_done}: p={K.shape[1]} J={J:.4g} chi2={chi2:.4g} on {s_edges.size - 1} layers")
    while not converged and it_done < n_iter:
        H = K.T @ Se_inv @ K + Sa_inv
        rhs = K.T @ Se_inv @ r - Sa_inv @ (x - x_a)                       # -grad J
        if curv is not None:                                              # Re-linearized at each iterate
            g_c, G_c = curv(x)
            H, rhs = H + G_c.T @ G_c, rhs - G_c.T @ g_c
        if ntol is not None and rhs @ solve(H, rhs, assume_a="pos") <= ntol ** 2:
            log(f"iteration {it_done}: the Newton decrement is at most {ntol} -> converged")
            converged = True
        else:
            nu = 2.0
            for bt in range(MAX_BACKTRACK):
                dx = solve(H + lm_cur * Sa_inv, rhs, assume_a="pos")
                x_new = fwd.clamp(x + dx, k)
                Fx_new = np.asarray(fwd.forward(x_new, s_nodes, s_edges), float)
                J_new, chi2_new, r_new = cost(x_new, Fx_new)
                pred = 0.5 * float(dx @ (lm_cur * (Sa_inv @ dx) + rhs))   # The model's reduction (>= 0)
                rho = (J - J_new) / pred if pred > 0.0 else 1.0
                if J_new < J:
                    break
                lm_cur = min(lm_cur * nu, LM_MAX)
                nu *= 2.0
            else:
                log(f"iteration {it_done}: no step lowers J -> converged")
                converged = True
            if not converged:
                rel = (J - J_new) / max(J, 1e-300)
                step_small = xtol is not None and np.linalg.norm(x_new - x) < xtol * (np.linalg.norm(x_new) + xtol)
                x, Fx, r, J, chi2 = x_new, Fx_new, r_new, J_new, chi2_new
                K = np.asarray(fwd.jacobian(x, s_nodes, s_edges), float)
                history.append(J)
                lm_cur = max(lm_cur * max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3), LM_MIN)
                log(f"iteration {it_done}: J={J:.4g} chi2={chi2:.4g} rel={rel:.2e} ({bt + 1} trial steps)")
                it_done += 1
                converged = (cost_rtol is not None and rel < cost_rtol) or step_small
        if checkpoint_path is not None:
            _save_gn_checkpoint(checkpoint_path, x, lm_cur, history, it_done, converged)
    return x, K, Fx, history, converged


def gauss_newton_oe(fwd, y, s_nodes, s_edges, x_a, Sa, Se, *, eps, x0=None, n_iter=12, lm=0.0, xtol=1e-4,
                    cost_rtol=None, ntol=None, verbose=False, checkpoint_path=None, curvature_lambda=0.0):
    """The maximum a posteriori state on the grid ``s_nodes`` (Rodgers' optimal estimation, by Levenberg-Marquardt,
    `_gn_inner`) from ``x0`` (default ``x_a``), on the layer edges ``s_edges``; while the layering error at the
    solution exceeds ``eps``, the minimization goes on from there on the layer count the error predicts
    (`layers.tier`; `docs/RETRIEVAL.md`, sections Forward and Estimation). ``curvature_lambda`` > 0 adds the
    adiabat-neutral curvature penalty. Each layering keeps its own checkpoint, ``<checkpoint_path>_L<layers>.ckpt.npz``.
    Returns an `OEResult`."""
    s_nodes = np.asarray(s_nodes, float)
    p = len(s_nodes) + 2
    if np.shape(x_a) != (p,) or np.shape(Sa) != (p, p) or (x0 is not None and np.shape(x0) != (p,)):
        raise ValueError(f"the state on {len(s_nodes)} nodes has {p} entries: the nodes, r_base and tau_bot")
    x, history = np.asarray(x_a if x0 is None else x0, float), []
    while True:
        ckpt = None if checkpoint_path is None else f"{checkpoint_path}_L{s_edges.size - 1}.ckpt.npz"
        x, K, Fx, run, converged = _gn_inner(
            fwd, s_nodes, s_edges, y, x, np.asarray(x_a, float), np.asarray(Sa, float), np.asarray(Se, float), n_iter,
            lm, xtol, cost_rtol, ntol, verbose, ckpt, float(curvature_lambda))
        history += run
        error = layers.layering_error(Fx, fwd.forward(x, s_nodes, layers.halved(s_edges)), Se)
        if error <= eps:
            return OEResult(x=x, tau_nodes=s_nodes, x_a=np.asarray(x_a), Sa=np.asarray(Sa), Se=np.asarray(Se), K=K,
                            y=np.asarray(y), Fx=Fx, s_edges=s_edges, layering_error=error, cost_history=history,
                            converged=converged)
        n = s_edges.size - 1
        s_edges = layers.depth_resolution_edges(np.append(s_nodes, 1.0), float(np.exp(x[-1])),
                                                layers.tier(n, error, eps, n + 1))


def remap_state(fwd, x, s_old, s_new):
    """The log state on the grid ``s_new`` carrying the profile, r_base and tau_bot of ``x`` on ``s_old``."""
    _, r_base, tau_bot = fwd.split(x, len(s_old))
    phys = np.append(fwd.profile(x, s_old, np.asarray(s_new, float) * float(tau_bot)), [float(r_base), float(tau_bot)])
    return np.log(phys)


TWO_POINT = np.zeros(1)        # the grid of the adiabatic retrieval: the cloud top; the base is implicit


def retrieve_tau_bot(fwd, y, Se, clim, s_nodes, eps):
    """A quick estimate of tau_bot, with r_e pinned to the climatological adiabat (standard deviation 0.1 um): a few
    damped iterations on the full observation, which with r_e fixed the conservative bands dominate. It sets where the
    retrieval starts (`docs/RETRIEVAL.md`, section Estimation). ``eps`` goes to `choose_layering`.
    Returns ``(tau_bot, sigma)``, physical."""
    x_a, Sa = _joint_prior(s_nodes, clim["r_top_mean"], clim["r_base_mean"], clim["tau_bot_mean"], 0.1, 0.1,
                           clim["tau_bot_std"], 0.5, None)
    res = gauss_newton_oe(fwd, y, s_nodes, choose_layering(fwd, x_a, s_nodes, Se, eps), x_a, Sa, Se,
                          eps=eps, n_iter=4, lm=1e-1, xtol=2e-2)
    tau_bot = float(fwd.split(res.x, len(s_nodes))[2])
    return tau_bot, tau_bot * float(np.sqrt(posterior_diagnostics(res.K, res.Sa, res.Se).S_hat[-1, -1]))


def retrieve_two_point(fwd, y, Se, clim, *, eps, corr_length=None, tau_pre=None, **gn_kw):
    """The adiabatic (two-point) retrieval ``x = [ln r_top, ln r_base, ln tau_bot]`` with the climatological prior:
    the first pass, whose solution is where the nodes of the multi-point retrieval are selected and from which it
    starts (`docs/RETRIEVAL.md`, section Estimation). It starts at the pre-retrieved tau_bot (`retrieve_tau_bot`;
    ``tau_pre = (tau_bot, sigma)`` if already done), on the layering `choose_layering` sets there.
    ``gn_kw`` goes to `gauss_newton_oe`. Returns ``(result, tau_bot_pre, sigma_tau_bot_pre)``."""
    tau0, sig0 = retrieve_tau_bot(fwd, y, Se, clim, TWO_POINT, eps) if tau_pre is None else tau_pre
    x_a, Sa = make_climatology_prior(TWO_POINT, clim, corr_length)
    x0 = make_climatology_prior(TWO_POINT, dict(clim, tau_bot_mean=tau0), corr_length)[0]
    s_edges = choose_layering(fwd, x0, TWO_POINT, Se, eps)
    return gauss_newton_oe(fwd, y, TWO_POINT, s_edges, x_a, Sa, Se, eps=eps, x0=x0, **gn_kw), tau0, sig0


def layering_shift(fwd, res):
    """The first-order bias of the retrieval ``res`` (an `OEResult`) from its layering, scaled to converged layers as
    `layers.layering_error` is, in posterior standard deviations in its worst direction: (4/3) sqrt(d^T S_hat d), d the
    change of the data gradient K^T Se^-1 (y - F) at the solution when every layer is halved. Beyond the layering error
    of the reflectances, it carries that of the Jacobian times the residual, which a poor fit makes large
    (`docs/RETRIEVAL.md`, section Forward). The curvature penalty, if any, is left out of S_hat."""
    s_h = layers.halved(res.s_edges)
    F_h = np.asarray(fwd.forward(res.x, res.tau_nodes, s_h), float)
    K_h = np.asarray(fwd.jacobian(res.x, res.tau_nodes, s_h), float)
    Se_inv = np.linalg.inv(res.Se)
    d = K_h.T @ Se_inv @ (res.y - F_h) - res.K.T @ Se_inv @ (res.y - res.Fx)
    return 4.0 / 3.0 * float(np.sqrt(d @ posterior_diagnostics(res.K, res.Sa, res.Se).S_hat @ d))


def parameter_error_cov(F_assumed, F_perturbed, step, sigma):
    """Forward-model parameter error in measurement space (Rodgers 2000, section 3.2.2): ``S = K_b sigma_b^2 K_b^T``,
    ``K_b`` the finite difference ``(F_perturbed - F_assumed) / step`` of the reflectances with respect to a parameter
    the retrieval assumes (v_e), ``sigma_b`` its uncertainty. Rank one; added to ``Se``. Returns ``(S, K_b)``."""
    Kb = (np.asarray(F_perturbed, float) - np.asarray(F_assumed, float)) / float(step)
    return float(sigma) ** 2 * np.outer(Kb, Kb), Kb


# ============================================================================
# 4. Node selection: the hybrid (section Node selection)
# ============================================================================
@dataclass
class Pool:
    """The candidate pool: normalized depths ``s`` from the cloud top (0) to the base (1), the profile ``re`` there, the
    cloud's ``tau_bot`` and ``K``, the Jacobian of the observation to ln r_e at every ``s`` and to ln tau_bot (last
    column), at the profile, which is r_e^5-linear through every ``s``."""
    s: np.ndarray
    re: np.ndarray
    tau_bot: float
    K: np.ndarray


def resolution_candidates(grid, tau_bot, h=0.5, s_max=0.98):
    """Candidate node depths (normalized) at equal steps of the depth resolution: u(tau) = ln(RES_A + RES_B tau) / RES_B
    counts resolution widths from the top, and the candidates are u(0) + k h, k >= 1 (two per width), down to ``s_max``
    tau_bot. Candidates within 1 % in depth of a node of ``grid`` other than the top are dropped."""
    u = lambda t: np.log(RES_A + RES_B * np.asarray(t, float)) / RES_B
    n = int(np.floor((u(s_max * tau_bot) - u(0.0)) / h))
    s = (np.exp(RES_B * (u(0.0) + h * np.arange(1, n + 1))) - RES_A) / RES_B / tau_bot
    knots = np.asarray(grid, float)[1:]
    return s[np.min(np.abs(np.log(s[:, None] / knots[None, :])), axis=1, initial=np.inf) > 0.01]


def veiled_core_knots(tau_i, tau_bot):
    """Normalized depths of the veiled core's knots: the interface ``tau_i`` (`interface_depth`) and below it the
    resolution lattice at one width, u(tau_i) + k, down to one width above the base; none if the interface lies within
    a width of the base (`docs/RETRIEVAL.md`, section Node selection)."""
    u = lambda t: np.log(RES_A + RES_B * np.asarray(t, float)) / RES_B
    k = np.arange(int(np.floor(u(tau_bot) - u(tau_i))))
    return (np.exp(RES_B * (u(tau_i) + k)) - RES_A) / RES_B / tau_bot


def interface_depth(table, r_top, transport_depth):
    """The optical depth of the veiled core's interface: where the transport depth (1 - g) tau reaches
    ``transport_depth`` (1: the end of the forward drift; 1 - g/e: the e-folding of directional memory), g the asymmetry
    factor of the table's first band (0.55 um, the deepest-seeing) at the cloud-top r_e (`docs/RETRIEVAL.md`, section
    Node selection)."""
    re = np.linspace(float(table["re_min"]), float(table["re_max"]), int(table["n_re"]))
    return transport_depth / (1.0 - float(np.interp(r_top, re, np.asarray(table["leg"])[0, :, 1])))


def candidate_pool(fwd, x, s_nodes, s_cand, Se, eps):
    """The pool at the log state ``x`` on the grid ``s_nodes``: its knots, the candidates ``s_cand`` and the base, with
    one forward-mode pass per column, on the layering `choose_layering` sets for the pool's knots.
    Inserting a knot on an r_e^5-linear segment leaves the profile unchanged, so the Jacobian of the retrieval on any
    subset of the pool is a product with the pool's (`reduced_jacobian`)."""
    tau_bot = float(np.exp(x[-1]))
    s = np.unique(np.r_[s_nodes, s_cand, 1.0])
    re = fwd.profile(x, s_nodes, s * tau_bot)
    s_edges = choose_layering(fwd, np.log(np.append(re, tau_bot)), s[:-1], Se, eps)
    K = fwd.pool_jacobian(re, s, tau_bot, s_edges) * np.append(re, tau_bot)[None, :]   # To d / d ln r_e, ln tau_bot
    fwd.release_compiled()
    return Pool(s=s, re=re, tau_bot=tau_bot, K=K)


def node_transform(pool, sel):
    """d [ln r_e at the pool, ln tau_bot] / d [ln r_e at the pool nodes ``sel`` (top first), ln r_base, ln tau_bot] for
    the r_e^5-linear profile through those nodes and the base: ``((P + 1) x (len(sel) + 2))``."""
    knots = np.append(np.asarray(sel, int), pool.s.size - 1)
    P, nk = pool.s.size, knots.size
    r5k = pool.re[knots] ** 5
    seg = np.clip(np.searchsorted(knots, np.arange(P), side="right") - 1, 0, nk - 2)
    lam = (pool.s - pool.s[knots[seg]]) / (pool.s[knots[seg + 1]] - pool.s[knots[seg]])
    r5 = (1.0 - lam) * r5k[seg] + lam * r5k[seg + 1]
    T = np.zeros((P + 1, nk + 1))
    T[np.arange(P), seg] = (1.0 - lam) * r5k[seg] / r5
    T[np.arange(P), seg + 1] += lam * r5k[seg + 1] / r5
    T[P, nk] = 1.0
    return T


def reduced_jacobian(pool, sel):
    """The Jacobian of the retrieval on the pool nodes ``sel`` (state [nodes, r_base, tau_bot]), from the pool's."""
    return pool.K @ node_transform(pool, sel)


def _gn_drop(J, R, Sinv, p):
    """Data-chi2 drop of one linearized MAP step for each whitened residual column of R, with the whitened Jacobian J,
    the prior precision ``Sinv`` and the prior gradient ``p = Sinv (z0 - x_a)``."""
    JD = J @ np.linalg.solve(J.T @ J + Sinv, J.T @ R - p[:, None])
    return 2.0 * np.sum(R * JD, axis=0) - np.sum(JD ** 2, axis=0)


def set_scores(pool, Lw, grid, adds, R, prior_builder):
    """Predicted data-chi2 drop from inserting each knot set of ``adds`` (lists of s) into ``grid``, beyond that of the
    same step on ``grid`` itself, for each whitened residual column of ``R`` (``Lw``: the whitened pool Jacobian). The
    step uses the refit's own prior on the new grid, mean and correlations, so the score predicts what the refit can
    deliver."""
    def drop(g):
        sel = np.array([int(np.argmin(np.abs(pool.s - v))) for v in g])
        x_a, Sa = prior_builder(np.asarray(g, float))
        z0 = np.r_[np.log(pool.re[np.r_[sel, pool.s.size - 1]]), np.log(pool.tau_bot)]
        Sinv = np.linalg.inv(Sa)
        return _gn_drop(Lw @ node_transform(pool, sel), R, Sinv, Sinv @ (z0 - x_a))
    base = drop(np.asarray(grid, float))
    return np.array([drop(np.sort(np.r_[grid, a])) - base for a in adds])


def hybrid_test(pool, s_cand, y, Fx, Se, prior_builder, n_state, noisy):
    """The hybrid's test at the solution ``Fx`` of the retrieval on the grid of the pool's first node (the two-point
    retrieval): whether the measurement rejects it (`docs/RETRIEVAL.md`, section Node selection). It fires if

    - the chi2 gate: chi2 exceeds the 95th percentile of chi2 with ``m - n_state`` degrees of freedom (``noisy``), or
      for a noise-free measurement that percentile less the degrees of freedom (the excess at which noise would make
      the test fail half the time); or
    - the best single insertion of a candidate ``s_cand`` is predicted to lower chi2 by at least 2 (`set_scores`).
    """
    from scipy.stats import chi2 as chi2_distribution
    L = np.linalg.cholesky(Se)
    Lw, r = np.linalg.solve(L, pool.K), np.linalg.solve(L, np.asarray(y, float) - np.asarray(Fx, float))
    grid = pool.s[:1]
    d = set_scores(pool, Lw, grid, [[s] for s in s_cand], r[:, None], prior_builder)[:, 0]
    dof = r.size - n_state
    q95 = float(chi2_distribution.ppf(0.95, dof))
    threshold = q95 if noisy else q95 - dof
    chi2 = float(r @ r)
    j = int(np.argmax(d))
    return dict(chi2=chi2, chi2_threshold=threshold, gate=chi2 > threshold, dchi2=d, s_star=float(s_cand[j]),
                dchi2_max=float(d[j]), rule2=bool(d[j] >= 2.0), fire=bool(chi2 > threshold or d[j] >= 2.0))


def _dofs(F, Sa):
    return float(np.trace(np.linalg.solve(F + np.linalg.inv(Sa), F)))


def greedy_nodes(pool, Se, prior_builder, min_gain=0.5, k_max=8):
    """Greedy node selection on the pool: from the two-point grid (the top), add the candidate that most raises the
    DOFS of the retrieval on the resulting grid, under ``prior_builder(grid) -> (x_a, Sa)``, while that gain is at least
    ``min_gain`` (the measurement then supplies at least half of the new degree of freedom), up to ``k_max`` nodes.
    Scoring the grid the retrieval would use makes the choice insensitive to how densely the pool samples a region.
    Returns ``(sel, info)``: sorted pool indices (top first) and the order, gains and DOFS path."""
    P = pool.s.size
    F = pool.K.T @ np.linalg.solve(Se, pool.K)

    def dofs_of(sel):
        T = node_transform(pool, sel)
        return _dofs(T.T @ F @ T, prior_builder(pool.s[sel])[1])

    sel, order, gains, path = [0], [0], [], [dofs_of([0])]
    while len(sel) < min(k_max, P - 1):
        cands = [j for j in range(1, P - 1) if j not in sel]
        vals = [dofs_of(sorted(sel + [j])) for j in cands]
        best = int(np.argmax(vals))
        if vals[best] - path[-1] < min_gain:
            break
        sel = sorted(sel + [cands[best]])
        order.append(cands[best])
        gains.append(float(vals[best] - path[-1]))
        path.append(vals[best])
    return np.asarray(sel, int), dict(order=order, gains=gains, dofs_path=path)


# ============================================================================
# 5. Posterior diagnostics (section Posterior and metrics)
# ============================================================================
@dataclass
class Posterior:
    S_hat: np.ndarray          # posterior covariance
    error: np.ndarray          # sqrt(diag(S_hat))
    A: np.ndarray              # averaging kernel matrix
    dofs: float                # degrees of freedom for signal, tr(A)
    sic: float                 # Shannon information content, bits
    data_fraction: np.ndarray  # per state element: 1 - S_hat_ii / Sa_ii


def posterior_diagnostics(K, Sa, Se):
    """Rodgers' posterior: ``S_hat = (K^T Se^-1 K + Sa^-1)^-1``, ``A = S_hat K^T Se^-1 K``, DOFS = tr A,
    SIC = 1/2 log2 |Sa| / |S_hat| (bits) and the fraction of each element's variance the measurement removes."""
    K, Sa = np.asarray(K, float), np.asarray(Sa, float)
    KtSeK = K.T @ np.linalg.solve(np.asarray(Se, float), K)
    S_hat = np.linalg.inv(KtSeK + np.linalg.inv(Sa))
    A = S_hat @ KtSeK
    sic = 0.5 * (np.linalg.slogdet(Sa)[1] - np.linalg.slogdet(S_hat)[1]) / np.log(2.0)
    return Posterior(S_hat=S_hat, error=np.sqrt(np.diag(S_hat)), A=A, dofs=float(np.trace(A)), sic=float(sic),
                     data_fraction=1.0 - np.diag(S_hat) / np.diag(Sa))


def dofs_by_component(post, n_nodes):
    """The DOFS split into the profile nodes, r_base and tau_bot (the diagonal of A)."""
    d = np.diag(np.asarray(post.A, float))
    return dict(profile=float(d[:n_nodes].sum()), profile_nodes=d[:n_nodes].copy(), r_base=float(d[n_nodes]),
                tau_bot=float(d[n_nodes + 1]), total=float(d.sum()))


# ============================================================================
# 6. Profile-shape metric and the best-fit adiabat (section Posterior and metrics)
# ============================================================================
def _mass_cdf(re, tau):
    """CDF of the r_e-mass density p(tau) ~ r_e(tau) over the profile's support: sorted (tau, F), F from 0 to 1."""
    o = np.argsort(np.asarray(tau, float))
    tau, re = np.asarray(tau, float)[o], np.asarray(re, float)[o]
    c = np.concatenate([[0.0], np.cumsum(0.5 * (re[1:] + re[:-1]) * np.diff(tau))])
    return tau, (c / c[-1] if c[-1] > 0 else np.linspace(0.0, 1.0, len(tau)))


def wasserstein_tau(re1, tau1, re2, tau2, n_grid=512):
    """1-Wasserstein distance (optical-depth units) between two r_e(tau) profiles as r_e-mass densities over absolute
    optical depth, on the support [0, larger tau_bot], so that a tau_bot mismatch counts. Insensitive to oscillations
    (it compares integrated CDFs); magnitude is normalized out and carried by the LWP bias."""
    t1, F1 = _mass_cdf(re1, tau1)
    t2, F2 = _mass_cdf(re2, tau2)
    tb = max(t1[-1], t2[-1])
    if tb <= 0:
        return 0.0
    g = np.linspace(0.0, tb, n_grid)
    F1g, F2g = np.interp(g, t1, F1, left=0.0, right=1.0), np.interp(g, t2, F2, left=0.0, right=1.0)
    return float(np.trapezoid(np.abs(F1g - F2g), g))


def best_fit_adiabatic(s_eval, re_truth, tau_bot, *, metric="w1", Sinv=None, bounds=(2.0, 25.0)):
    """The best r_e^5-linear (adiabatic) profile ``(r_base^5 + (r_top^5 - r_base^5)(1 - s))^(1/5)`` for a truth
    sampled at the normalized depths ``s_eval``, given the true ``tau_bot``: the lowest error an adiabatic retrieval
    could reach.

    ``metric="w1"``: minimizes `wasserstein_tau`, which sees only the ratio r_base / r_top, so the fit is over that
    ratio and the scale matches the truth's int r_e dtau (no LWP bias). ``metric="maha"``: least squares in the
    posterior precision ``Sinv`` over (r_top, r_base) in ``bounds``, at the retrieval's nodes; returns ``d2``.
    Returns ``dict(r_top, r_base, re_fit, success, metric[, w1][, d2])``."""
    s_eval, re_truth = np.asarray(s_eval, float), np.asarray(re_truth, float)
    lo, hi = float(bounds[0]), float(bounds[1])

    def curve(p):
        return (p[1] ** 5 + (p[0] ** 5 - p[1] ** 5) * (1.0 - s_eval)) ** 0.2

    if metric == "maha":
        from scipy.optimize import least_squares
        L = np.linalg.cholesky(np.asarray(Sinv, float))
        p0 = [float(np.clip(re_truth[np.argmin(s_eval)], lo, hi)), float(np.clip(re_truth[np.argmax(s_eval)], lo, hi))]
        sol = least_squares(lambda p: L.T @ (curve(p) - re_truth), p0, bounds=([lo, lo], [hi, hi]))
        d = curve(sol.x) - re_truth
        return dict(r_top=float(sol.x[0]), r_base=float(sol.x[1]), re_fit=curve(sol.x), success=bool(sol.success),
                    metric=metric, d2=float(d @ np.asarray(Sinv, float) @ d))
    from scipy.optimize import minimize_scalar
    tau_eval = s_eval * float(tau_bot)
    sol = minimize_scalar(lambda ratio: wasserstein_tau(re_truth, tau_eval, curve((1.0, ratio)), tau_eval),
                          bounds=(lo / hi, hi / lo), method="bounded", options=dict(xatol=1e-6))
    shape = curve((1.0, float(sol.x)))
    c = float(np.trapezoid(re_truth, tau_eval) / np.trapezoid(shape, tau_eval))
    return dict(r_top=c, r_base=c * float(sol.x), re_fit=c * shape, w1=float(sol.fun), success=bool(sol.success),
                metric=metric)
