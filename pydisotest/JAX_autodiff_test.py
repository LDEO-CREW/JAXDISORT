import numpy as np
import jax
import jax.numpy as jnp
import JAXDISORT
from math import pi
import pytest

# ======================================================================================================
# Test Problem JAX autodiff: derivatives of every output with respect to every float input
# ======================================================================================================
# Forward mode (`jax.jvp`, `jax.jacfwd`) against central finite differences along random directions, and reverse mode
# (`jax.vjp`, `jax.jacrev`, `jax.grad`) against forward mode by the dot-product test <w, J v> = <J^T w, v>, with the
# solve traced under `jax.jit`. Also the derivatives with respect to the evaluation points tau, phi and mu.

H = 1e-6               # Step of the central finite differences, relative to each input
FD_RTOL = 1e-6         # Finite differences are accurate to about 1e-9
DOT_RTOL = 1e-9        # Forward and reverse mode agree to rounding, amplified by the conditioning of mode 0 (3.6e-11 seen)


def two_term_HG(g1, g2, w, NLeg_all):
    ell = np.arange(NLeg_all)
    return w * g1**ell + (1 - w) * g2**ell


def check_derivatives(F, params, seed, n_directions=2):
    """`F` maps a dict of float arrays to a 1D array."""
    rng = np.random.default_rng(seed)
    F = jax.jit(F)
    y = F(params)
    assert np.all(np.isfinite(np.asarray(y)))

    def random_direction():
        v = {}
        for name, x in params.items():
            d = rng.normal(size=np.shape(x)) * np.maximum(np.abs(np.asarray(x)), 1e-3)
            if name == "Leg_coeffs_all":
                d[:, 0] = 0  # The zeroth coefficient is 1
            v[name] = jnp.asarray(d)
        return v

    def axpy(a, v):
        return {name: params[name] + a * v[name] for name in params}

    for _ in range(n_directions):
        v = random_direction()
        y_dot = np.asarray(jax.jvp(F, (params,), (v,))[1])
        finite_difference = (np.asarray(F(axpy(H, v))) - np.asarray(F(axpy(-H, v)))) / (2 * H)
        scale = np.max(np.abs(y_dot))
        print(f"forward mode against finite differences: {np.max(np.abs(y_dot - finite_difference)) / scale:.1e}")
        assert np.max(np.abs(y_dot - finite_difference)) <= FD_RTOL * scale, (
            f"forward mode against finite differences: {np.max(np.abs(y_dot - finite_difference)) / scale:.1e}"
        )
        w = jnp.asarray(rng.normal(size=y.shape))
        cotangent = jax.vjp(F, params)[1](w)[0]
        forward = float(np.sum(np.asarray(w) * y_dot))
        reverse = sum(float(np.sum(np.asarray(cotangent[name]) * np.asarray(v[name]))) for name in params)
        print(f"dot-product test: {abs(forward - reverse) / np.sum(np.abs(np.asarray(w) * y_dot)):.1e}")
        assert abs(forward - reverse) <= DOT_RTOL * np.sum(np.abs(np.asarray(w) * y_dot)), (
            f"dot-product test: {forward} against {reverse}"
        )


def check_jacobians(F, params, name, seed):
    """`jax.jacfwd` and `jax.jacrev` with respect to `params[name]` against finite differences column by column."""
    F = jax.jit(F)
    x = params[name]
    G = lambda x_: F(dict(params, **{name: x_}))
    J_fwd = np.asarray(jax.jacfwd(G)(x)).reshape(-1, np.size(x))
    J_rev = np.asarray(jax.jacrev(G)(x)).reshape(-1, np.size(x))
    assert np.max(np.abs(J_fwd - J_rev)) <= DOT_RTOL * np.max(np.abs(J_fwd)) * 100
    h = H * np.maximum(np.abs(np.ravel(np.asarray(x))), 1e-3)
    for j in np.random.default_rng(seed).choice(np.size(x), size=min(3, np.size(x)), replace=False):
        e = np.zeros(np.size(x))
        e[j] = h[j]
        e = jnp.asarray(e.reshape(np.shape(x)))
        column = (np.asarray(G(x + e)) - np.asarray(G(x - e))) / (2 * h[j])
        assert np.max(np.abs(J_fwd[:, j] - column)) <= FD_RTOL * max(np.max(np.abs(J_fwd[:, j])), 1e-12 * np.max(np.abs(J_fwd)))


# ===== The retrieval configuration =====

def test_autodiff_retrieval_configuration():
    # ToA radiances at 24 views of a 16-layer cloud with a strongly forward-scattering phase function (1536 moments),
    # delta-M scaling with NT corrections, 48 streams, 32 Fourier modes and a Lambertian ocean surface
    print()
    NQuad, NLayers = 48, 16
    tau_bot = 10.0
    tau_arr = tau_bot * (np.arange(1, NLayers + 1) / NLayers) ** 2
    Leg_coeffs_all = np.tile(two_term_HG(0.9, -0.3, 0.95, 1536), (NLayers, 1))
    Leg_coeffs_all *= np.linspace(1, 0.97, NLayers)[:, None] ** np.arange(1536)[None, :]  # Varies with depth
    params = dict(
        tau_arr=jnp.asarray(tau_arr),
        omega_arr=jnp.asarray(np.linspace(0.99999, 0.99, NLayers)),
        Leg_coeffs_all=jnp.asarray(Leg_coeffs_all),
        f_arr=jnp.asarray(Leg_coeffs_all[:, NQuad]),
        albedo=jnp.asarray(0.06),
        mu0=jnp.asarray(0.8),
        I0=jnp.asarray(pi),
        phi0=jnp.asarray(0.0),
    )
    mu_views = np.linspace(0.2, 0.99, 24)
    phi_views = np.array([0.5, 2.0])

    def F(p):
        u = JAXDISORT.jaxdisort(
            p["tau_arr"], p["omega_arr"], p["Leg_coeffs_all"], p["mu0"], p["I0"], p["phi0"], NQuad,
            f_arr=p["f_arr"], NT_cor=True, BDRF=[p["albedo"]], NFourier=32, interpolate_mu=True,
        )[-1]
        return jnp.ravel(u(mu_views, 0.0, phi_views))

    check_derivatives(F, params, seed=0, n_directions=1)
    check_jacobians(F, params, "omega_arr", seed=0)
    grad = jax.grad(lambda p: jnp.sum(F(p)))(params)
    assert all(np.all(np.isfinite(np.asarray(g))) for g in grad.values())


# ===== Feature configurations =====

def feature_config(PS, beam=True):
    tau_arr = np.array([0.7, 2.0, 4.5])
    Leg_coeffs_all = np.array([0.85, 0.6, 0.2])[:, None] ** np.arange(24)[None, :]
    params = dict(
        tau_arr=jnp.asarray(tau_arr),
        omega_arr=jnp.asarray([0.9, 0.8, 0.6]),
        Leg_coeffs_all=jnp.asarray(Leg_coeffs_all),
        f_arr=jnp.asarray(Leg_coeffs_all[:, 8]),
        s_poly_coeffs=jnp.asarray([[1.0, 0.3, -0.05], [2.0, 0.1, 0.02], [1.5, -0.2, 0.01]]),
        b_pos=jnp.asarray(0.3),
        b_neg=jnp.asarray(0.1),
        albedo=jnp.asarray(0.3),
    )
    if beam:
        params.update(mu0=jnp.asarray(0.6), I0=jnp.asarray(1.3), phi0=jnp.asarray(1.0))
    if PS:
        params["radii_arr"] = jnp.asarray(6371.0 + np.array([60.0, 40.0, 15.0, 0.0]))
    return params


def solve(p, NQuad=8, **kwargs):
    beam = "I0" in p
    BDRF = [p["albedo"], lambda mu, neg_mup: 0.05 * jnp.outer(mu, neg_mup)]
    return JAXDISORT.jaxdisort(
        p["tau_arr"], p["omega_arr"], p["Leg_coeffs_all"], p["mu0"] if beam else 0.0, p["I0"] if beam else 0.0,
        p["phi0"] if beam else 1.0, NQuad,
        f_arr=p["f_arr"], NT_cor=True, s_poly_coeffs=p["s_poly_coeffs"], b_pos=p["b_pos"], b_neg=p["b_neg"],
        BDRF=BDRF, radii_arr=p.get("radii_arr", np.array([])), **kwargs,
    )


tau_eval = np.array([0.3, 1.1, 2.6, 4.0])  # Inside the layers: the derivatives with respect to `tau_arr` jump at them
phi_eval = np.array([0.4, 2.5])
mu_eval = np.array([-0.9, -0.35, 0.25, 0.7, 1.0])


@pytest.mark.parametrize("PS", [False, True])
def test_autodiff_at_quadrature_nodes(PS):
    # Fluxes, actinic fluxes, u0 and u at the quadrature nodes, for each `tau_derivative_order`; with the
    # pseudo-spherical correction (TMS correction only) and without (TMS and IMS corrections)
    print()

    def F(p):
        _, flux_up, flux_down, u0, u = solve(p)
        outputs = []
        for order in (-1, 0, 1):
            outputs += [flux_up(tau_eval, order), *flux_down(tau_eval, order), u0(tau_eval, order), u(tau_eval, phi_eval, order)]
            outputs += [Fa(tau_eval, order) for Fa in JAXDISORT.subroutines.generate_diff_act_flux_funcs(u0)]
        return jnp.concatenate([jnp.ravel(x) for x in outputs])

    params = feature_config(PS)
    check_derivatives(F, params, seed=1)
    check_jacobians(F, params, "s_poly_coeffs", seed=1)


def test_autodiff_IotS():
    # u0 and u at arbitrary polar angles in both hemispheres, including mu = 1, for each `tau_derivative_order`
    print()

    def F(p):
        _, _, _, u0, u = solve(p, NQuad=16, interpolate_mu=True)
        return jnp.concatenate([
            jnp.ravel(x) for order in (-1, 0, 1) for x in (u0(mu_eval, tau_eval, order), u(mu_eval, tau_eval, phi_eval, order))
        ])

    check_derivatives(F, feature_config(False), seed=2)


def test_autodiff_without_beam():
    # Thermal emission and boundary sources only
    print()

    def F(p):
        _, flux_up, flux_down, u0, u = solve(p)
        return jnp.concatenate([jnp.ravel(x) for x in (flux_up(tau_eval), flux_down(tau_eval)[0], u(tau_eval, phi_eval))])

    check_derivatives(F, feature_config(False, beam=False), seed=3)


def test_autodiff_evaluation_points():
    # With respect to the optical depth, the azimuthal angle and the polar angle at which the outputs are evaluated
    print()
    params = feature_config(False)

    def F(points):
        _, flux_up, _, _, u = solve(params, NQuad=16, interpolate_mu=True)
        return jnp.concatenate([jnp.ravel(flux_up(points["tau"])), jnp.ravel(u(points["mu"], points["tau"], points["phi"]))])

    points = dict(tau=jnp.asarray(tau_eval), phi=jnp.asarray(phi_eval), mu=jnp.asarray(mu_eval[:-1]))  # Not at |mu| = 1
    check_derivatives(F, points, seed=4)
    # The tau-derivative which autodiff gives is that of `tau_derivative_order = 1`, also at the boundaries of the layers
    tau_all = jnp.asarray(np.concatenate([tau_eval, [0.0], params["tau_arr"]]))
    _, flux_up, _, _, u = solve(params, NQuad=16, interpolate_mu=True)
    for f, df in (
        (lambda t: flux_up(t), lambda t: flux_up(t, 1)),
        (lambda t: u(mu_eval[:-1], t, phi_eval), lambda t: u(mu_eval[:-1], t, phi_eval, 1)),
    ):
        autodiff = np.asarray(jax.vmap(jax.jacfwd(f))(tau_all))
        analytic = np.asarray(jax.vmap(df)(tau_all))
        assert np.max(np.abs(autodiff - analytic)) <= 1e-10 * np.max(np.abs(analytic))
