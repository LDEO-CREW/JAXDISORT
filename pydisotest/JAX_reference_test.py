import numpy as np
import scipy as sc
import jax
import JAXDISORT
from JAXDISORT.subroutines import exprel, _legendre_p_all, generate_diff_act_flux_funcs, Gauss_Legendre_quad
from math import pi
import pytest

PythonicDISORT = pytest.importorskip("PythonicDISORT")  # The reference: pip install PythonicDISORT==2.0.1
from PythonicDISORT.subroutines import generate_diff_act_flux_funcs as reference_act_flux_funcs  # noqa: E402

# ======================================================================================================
# Test Problem JAX reference: JAXDISORT against PythonicDISORT 2.0.1, of which it is a port
# ======================================================================================================
# Seeded random configurations over every feature combination; every output at random points, for each
# `tau_derivative_order`, must agree with PythonicDISORT to 1e-10 relative to its largest value. The eigenproblem
# (Cholesky route), the banded solve (block Thomas) and the masked computations of JAXDISORT differ from
# PythonicDISORT only by rounding.

RTOL = 1e-10


def test_alias():
    assert JAXDISORT.pydisort is JAXDISORT.jaxdisort


def test_exprel():
    x = np.concatenate([-np.logspace(-20, 3, 200), [0.0], np.logspace(-20, 2.8, 200)])
    x = np.concatenate([x, np.nextafter(0.1, [0, 1]), np.nextafter(-0.1, [0, -1])])  # Either side of the series cutoff
    ref = sc.special.exprel(x)
    assert np.max(np.abs(np.asarray(exprel(x)) - ref) / ref) < 4e-16
    # Its derivative: the Taylor series sum_k k x^(k-1) / (k+1)! within |x| < 1, else ((x - 1) e^x + 1) / x^2
    k = np.arange(1, 30)
    derivative_ref = np.where(
        np.abs(x) < 1,
        np.sum(k * x[:, None] ** (k - 1) / sc.special.factorial(k + 1), axis=1),
        ((x - 1) * np.exp(x) + 1) / np.where(np.abs(x) < 1, 1, x) ** 2,
    )
    derivative = np.asarray(jax.vmap(jax.grad(exprel))(x))
    assert np.max(np.abs(derivative - derivative_ref) / np.abs(derivative_ref)) < 1e-14


def test_legendre_p_all():
    x = np.concatenate([np.linspace(-1, 1, 201), np.random.default_rng(0).uniform(-1, 1, 50)])
    for n in (0, 1, 2, 47, 1535):
        assert np.max(np.abs(np.asarray(_legendre_p_all(n, x)) - sc.special.legendre_p_all(n, x)[0])) < 1e-11


# ------------------------------------------------- Random configurations -------------------------------------------------

def Hapke(mu, neg_mup, dphi):
    cos_alpha = (mu * neg_mup - np.sqrt(1 - mu**2) * np.sqrt(1 - neg_mup**2) * np.cos(dphi)).clip(min=-1, max=1)
    B = 0.06 / (0.06 + np.tan(np.arccos(cos_alpha) / 2))
    H0 = (1 + 2 * neg_mup) / (1 + 2 * neg_mup * np.sqrt(0.4))
    H = (1 + 2 * mu) / (1 + 2 * mu * np.sqrt(0.4))
    return 0.6 / 4 / (mu + neg_mup) * ((1 + B) * (1 + cos_alpha / 2) + H0 * H - 1)


def random_config(seed):
    """Positional and keyword arguments of a random `jaxdisort` / `pydisort` call, and whether its `NLeg` is reduced."""
    rng = np.random.default_rng(seed)
    NQuad = int(rng.choice([4, 8, 12, 16, 24]))
    NLayers = int(rng.choice([1, 2, 3, 5, 8, 12]))
    tau_arr = np.cumsum(10 ** rng.uniform(-2, 1, NLayers))
    omega_arr = rng.uniform(0, 0.99, NLayers)
    omega_arr[rng.uniform(size=NLayers) < 0.15] = 0  # Some non-scattering layers
    g = rng.uniform(-0.3, 0.9, NLayers) if NQuad > 4 else rng.uniform(-0.3, 0.5, NLayers)
    Leg_coeffs_all = g[:, None] ** np.arange(3 * NQuad)[None, :]
    rayleigh = rng.uniform(size=NLayers) < 0.15  # Some Rayleigh layers (scattering only in Fourier modes 0 to 2)
    Leg_coeffs_all[rayleigh, 1:] = 0
    Leg_coeffs_all[rayleigh, 2] = 0.1
    beam = rng.uniform() < 0.8
    mu0, I0, phi0 = (rng.uniform(0.1, 1), rng.uniform(0.5, 2), rng.uniform(0, 2 * pi)) if beam else (0, 0, rng.uniform(0, 2 * pi))
    kwargs = {}
    NLeg = NQuad
    if rng.uniform() < 0.2:
        NLeg = kwargs["NLeg"] = int(rng.integers(1, NQuad + 1))
    if rng.uniform() < 0.3:
        kwargs["NFourier"] = int(rng.integers(1, NLeg + 1))
    if rng.uniform() < 0.6:
        kwargs["f_arr"] = Leg_coeffs_all[:, NLeg]
        kwargs["NT_cor"] = rng.uniform() < 0.7
    Nscoeffs = int(rng.choice([0, 1, 2, 3]))
    if Nscoeffs:
        kwargs["s_poly_coeffs"] = rng.uniform(0, 1, (NLayers, Nscoeffs))
    BDRF_kind = rng.choice(["none", "albedo", "modes", "beyond", "Hapke"])
    if BDRF_kind == "albedo":
        kwargs["BDRF"] = [rng.uniform(0, 1)]
    elif BDRF_kind == "modes":
        kwargs["BDRF"] = [0.2, lambda mu, neg_mup: 0.05 * np.outer(mu, neg_mup)]
    elif BDRF_kind == "beyond":  # More listed Fourier modes than are solved for: they singly reflect the beam
        kwargs["BDRF"] = [0.3] + [0.01 / (m + 1) for m in range(1, NQuad + 4)]
    elif BDRF_kind == "Hapke":
        kwargs["BDRF"] = Hapke
    if rng.uniform() < 0.3:
        kwargs["b_pos"] = rng.uniform(0, 1)
    elif rng.uniform() < 0.2:
        kwargs["b_pos"] = lambda mu, phi: 0.2 + 0.1 * mu * np.cos(phi - phi0)
    if rng.uniform() < 0.3:
        kwargs["b_neg"] = rng.uniform(0, 1)
    elif rng.uniform() < 0.2:
        kwargs["b_neg"] = lambda mu, phi: 0.1 + 0.05 * np.sqrt(1 - mu**2) * np.cos(2 * (phi - phi0))
    if beam and rng.uniform() < 0.25:
        kwargs["radii_arr"] = 6371 + np.concatenate([[60], np.sort(rng.uniform(0, 60, NLayers - 1))[::-1], [0]])
    if rng.uniform() < 0.15:
        kwargs["only_flux"] = True
    kwargs["use_banded_solver_NLayers"] = int(rng.choice([3, 5, 100]))
    return (tau_arr, omega_arr, Leg_coeffs_all, mu0, I0, phi0, NQuad), kwargs


def assert_close(ours, ref, what):
    ours, ref = np.asarray(ours), np.asarray(ref)
    scale = np.max(np.abs(ref), initial=0)
    diff = np.max(np.abs(ours - ref), initial=0)
    assert ours.shape == ref.shape, what
    assert diff <= RTOL * scale + 1e-14, f"{what}: max difference {diff:.1e}, relative {diff / max(scale, 1e-300):.1e}"


@pytest.mark.parametrize("seed", range(40))
def test_against_PythonicDISORT(seed):
    print()
    args, kwargs = random_config(seed)
    rng = np.random.default_rng(1000 + seed)
    tau_arr = args[0]
    tau = np.unique(np.concatenate([[0], tau_arr, rng.uniform(0, tau_arr[-1], 5)]))
    phi = rng.uniform(0, 2 * pi, 3)
    mu = np.concatenate([[-1, 1], rng.uniform(-1, 1, 6)])
    for interpolate_mu in (False, True):
        ours = JAXDISORT.jaxdisort(*args, **kwargs, interpolate_mu=interpolate_mu)
        ref = PythonicDISORT.pydisort(*args, **kwargs, interpolate_mu=interpolate_mu)
        assert len(ours) == len(ref)
        assert np.array_equal(ours[0], ref[0])
        points = (mu, tau) if interpolate_mu else (tau,)
        for order in (-1, 0, 1):
            assert_close(ours[1](tau, order), ref[1](tau, order), f"flux_up, order {order}")
            for k in range(2):
                assert_close(ours[2](tau, order)[k], ref[2](tau, order)[k], f"flux_down[{k}], order {order}")
            assert_close(ours[3](*points, order), ref[3](*points, order), f"u0, order {order}")
            for ours_act, ref_act in zip(generate_diff_act_flux_funcs(ours[3]), reference_act_flux_funcs(ref[3])):
                assert_close(ours_act(tau, order), ref_act(tau, order), f"actinic flux, order {order}")
            if len(ours) == 5:
                ours_u, ours_error = ours[4](*points, phi, order, True)
                ref_u, ref_error = ref[4](*points, phi, order, True)
                assert_close(ours_u, ref_u, f"u, order {order}, interpolate_mu={interpolate_mu}")
                assert np.abs(ours_error - ref_error) <= 1e-8 * max(ref_error, 1e-8), "Fourier error"


def test_resonance_against_PythonicDISORT():
    # `mu0` at a quadrature node makes high Fourier modes, which barely scatter, resonant: PythonicDISORT solves their
    # particular solutions by an SVD pseudoinverse and JAXDISORT by one in the eigenbasis. The two drop slightly
    # different directions, so the outputs need only agree closely.
    print()
    NQuad = 16
    tau_arr = np.array([0.5, 2.0, 4.0])
    Leg_coeffs_all = np.array([0.85, 0.6, 0.2])[:, None] ** np.arange(32)[None, :]
    mu0 = Gauss_Legendre_quad(NQuad // 2)[0][2]
    args = (tau_arr, np.array([0.9, 0.8, 0.6]), Leg_coeffs_all, mu0, pi / mu0, 0.9 * pi, NQuad)
    kwargs = dict(f_arr=Leg_coeffs_all[:, NQuad], NT_cor=True, BDRF=[0.1])
    tau = np.linspace(0, tau_arr[-1], 9)
    phi = np.array([0.0, 1.0, 2.0])
    ours = JAXDISORT.jaxdisort(*args, **kwargs)
    ref = PythonicDISORT.pydisort(*args, **kwargs)
    for name, ours_value, ref_value in (
        ("flux_up", ours[1](tau), ref[1](tau)),
        ("u", ours[4](tau, phi), ref[4](tau, phi)),
    ):
        diff = np.max(np.abs(np.asarray(ours_value) - ref_value)) / np.max(np.abs(ref_value))
        print(f"{name}: relative difference {diff:.1e}")
        assert diff < 1e-6
