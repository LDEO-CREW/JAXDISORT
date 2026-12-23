import numpy as np
import scipy as sc
import jax
import JAXDISORT
from JAXDISORT.subroutines import exprel
from JAXDISORT._solve_for_gen_and_part_sols import _asso_leg_table_by_offset

# ======================================================================================================
# Test Problem JAX unit: JAXDISORT's own functions against SciPy, and the `pydisort` alias
# ======================================================================================================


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


def test_legendre_polynomials():
    x = np.concatenate([np.linspace(-1, 1, 201), np.random.default_rng(0).uniform(-1, 1, 50)])
    for n in (0, 1, 2, 47, 1535):
        P = np.asarray(_asso_leg_table_by_offset(x, 1, n + 1, 32)[0])
        assert np.max(np.abs(P - sc.special.legendre_p_all(n, x)[0])) < 1e-11
