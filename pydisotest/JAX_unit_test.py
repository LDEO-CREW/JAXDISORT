import numpy as np
import scipy as sc
import jax
import JAXDISORT
from JAXDISORT.subroutines import exprel, _legendre_p_all

# ======================================================================================================
# Test Problem JAX unit: JAXDISORT's own functions against SciPy, and the `pydisort` alias
# ======================================================================================================


def test_alias():
    assert JAXDISORT.pydisort is JAXDISORT.jaxdisort


def test_exprel():
    # float32 arguments, up to where e^x / x overflows float32
    x = np.concatenate([-np.logspace(-20, 3, 200), [0.0], np.logspace(-20, 1.9, 200)]).astype(np.float32)
    cutoff = np.float32(0.1)
    x = np.concatenate([x, np.nextafter(cutoff, np.float32([0, 1])), np.nextafter(-cutoff, np.float32([0, -1]))]).astype(float)
    ref = sc.special.exprel(x)
    assert np.max(np.abs(np.asarray(exprel(x)) - ref) / ref) < 2e-7
    # Its derivative: the Taylor series sum_k k x^(k-1) / (k+1)! within |x| < 1, else ((x - 1) e^x + 1) / x^2
    k = np.arange(1, 30)
    derivative_ref = np.where(
        np.abs(x) < 1,
        np.sum(k * x[:, None] ** (k - 1) / sc.special.factorial(k + 1), axis=1),
        ((x - 1) * np.exp(x) + 1) / np.where(np.abs(x) < 1, 1, x) ** 2,
    )
    derivative = np.asarray(jax.vmap(jax.grad(exprel))(x))
    assert np.max(np.abs(derivative - derivative_ref) / np.abs(derivative_ref)) < 5e-6


def test_legendre_p_all():
    x = np.concatenate([np.linspace(-1, 1, 201), np.random.default_rng(0).uniform(-1, 1, 50)])
    for n in (0, 1, 2, 47, 1535):
        assert np.max(np.abs(np.asarray(_legendre_p_all(n, x)) - sc.special.legendre_p_all(n, x)[0])) < 1e-11
