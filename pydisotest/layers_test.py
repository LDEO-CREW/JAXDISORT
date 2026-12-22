import numpy as np

import JAXDISORT  # noqa: F401  (enables float64)
from JAXDISORT import layers, optics_table as ot, retrieval_oe as roe
from JAXDISORT.retrieval_oe import RetrievalForward
import pytest

# ======================================================================================================
# Test Problem layers: the layering of the forward model of a continuous profile
# ======================================================================================================


@pytest.fixture(scope="module")
def table():
    return ot.build_re_table([0.86, 2.13], 4.0, 12.0, 17, 0.1, n_radii=80, NLeg=160, n_gl=384)


def make_fwd(table, n_gauss=2, NQuad=8, correction=None):
    return RetrievalForward(table, NQuad=NQuad, NFourier=NQuad, mu0=0.8, I0=1.0, phi0=0.0,
                            view_mu=np.linspace(0.95, 0.3, 5), view_phi=np.full(5, np.pi), albedo=0.06,
                            re_bounds=(4.0, 12.0), tau_bounds=(0.1, 60.0), n_gauss=n_gauss, band_batch=1,
                            correction=correction)


def test_edges():
    """Every knot is an edge, every knot interval holds at least one layer, and within an interval the edges are at
    equal steps of u(tau) = ln(RES_A + RES_B tau)."""
    knots, tau_bot = np.array([0.0, 0.01, 0.3, 0.7, 1.0]), 20.0
    for n in (4, 8, 33):
        e = layers.depth_resolution_edges(knots, tau_bot, n)
        assert e.size == n + 1 and np.all(np.diff(e) > 0) and np.all(np.isin(knots, e))
        assert np.all(np.diff(np.searchsorted(e, knots)) >= 1)
        inside = e[(e > knots[2]) & (e < knots[3])]
        u = np.log(layers.RES_A + layers.RES_B * tau_bot * np.r_[knots[2], inside, knots[3]])
        np.testing.assert_allclose(np.diff(u), np.diff(u).mean(), rtol=1e-12)
    with pytest.raises(ValueError):
        layers.depth_resolution_edges(knots, tau_bot, 3)
    h = layers.halved(e)
    assert h.size == 2 * e.size - 1 and np.all(np.isin(e, h))


def test_edges_tied_shares():
    """Intervals that span equally many resolution widths are due equal shares: the odd layer goes to the upper one,
    whatever the rounding of the knots."""
    tau_bot = 20.0
    u = np.linspace(*np.log(layers.RES_A + layers.RES_B * tau_bot * np.array([0.0, 1.0])), 4)
    knots = (np.exp(u) - layers.RES_A) / (layers.RES_B * tau_bot)                              # Three equal intervals
    knots[[0, -1]] = 0.0, 1.0
    rng = np.random.default_rng(0)
    for _ in range(20):
        noisy = knots * (1 + 1e-10 * rng.standard_normal(4) * [0, 1, 1, 0])
        for n, counts in ((8, [3, 3, 2]), (16, [6, 5, 5])):
            edges = layers.depth_resolution_edges(noisy, tau_bot, n)
            np.testing.assert_array_equal(np.diff(np.searchsorted(edges, noisy)), counts)


def test_constant_profile(table):
    """A homogeneous cloud is one layer, however many it is split into."""
    x = np.log([8.0, 8.0, 8.0, 12.0])                                    # r_e 8 um everywhere, tau 12
    s_nodes = np.array([0.0, 0.4])
    fwd = make_fwd(table)
    y_one = np.asarray(fwd.forward(x, s_nodes, np.array([0.0, 1.0])))
    for edges in (layers.depth_resolution_edges([0.0, 0.4, 1.0], 12.0, 8), np.linspace(0, 1, 17) ** 3):
        np.testing.assert_allclose(np.asarray(fwd.forward(x, s_nodes, edges)), y_one, rtol=1e-12)


def test_layering_error(table):
    """The L-vs-2L estimate tracks the error against a converged layering, and the error falls as L grows."""
    x = np.log([11.0, 9.0, 5.0, 20.0])                                   # nodes at s = 0, 0.6; kinked; tau 20
    s_nodes, knots = np.array([0.0, 0.6]), np.array([0.0, 0.6, 1.0])
    Se = (0.005 * 0.3) ** 2 * np.eye(10)
    fwd = make_fwd(table)
    y_ref = np.asarray(fwd.forward(x, s_nodes, layers.depth_resolution_edges(knots, 20.0, 512)))
    errors = []
    for L in (4, 8, 16):
        edges = layers.depth_resolution_edges(knots, 20.0, L)
        y_L = np.asarray(fwd.forward(x, s_nodes, edges))
        estimate = layers.layering_error(y_L, np.asarray(fwd.forward(x, s_nodes, layers.halved(edges))), Se)
        true = float(np.linalg.norm(np.linalg.solve(np.linalg.cholesky(Se), y_L - y_ref)))
        errors.append(true)
        assert 0.5 < estimate / true < 2.0
    assert errors[0] > errors[1] > errors[2]


def test_tiers():
    """The ladder interleaves two doublings, and a tier is the coarsest that a second-order error predicts to meet the
    tolerance."""
    assert layers.LADDER[:8] == (8, 12, 16, 24, 32, 48, 64, 96)
    assert all(2 * n in layers.LADDER for n in layers.LADDER[:-2])
    assert [layers.tier(16, e, 1.0, 8) for e in (0.1, 1.0, 2.0, 4.0, 4.1)] == [8, 16, 24, 32, 48]
    assert layers.tier(16, 0.1, 1.0, 13) == 16


def test_choose_layering(table):
    """The layering a retrieval starts on meets the tolerance at its state: a loose tolerance takes the coarsest tier, a
    tight one the tier the error of the coarsest predicts, or a finer one."""
    x, s_nodes = np.log([11.0, 9.0, 5.0, 20.0]), np.array([0.0, 0.6])
    Se = (0.005 * 0.3) ** 2 * np.eye(10)
    fwd = make_fwd(table)
    error = lambda e: layers.layering_error(fwd.forward(x, s_nodes, e), fwd.forward(x, s_nodes, layers.halved(e)), Se)
    e16 = error(layers.depth_resolution_edges([0.0, 0.6, 1.0], 20.0, 16))
    loose = roe.choose_layering(fwd, x, s_nodes, Se, 8 * e16)
    tight = roe.choose_layering(fwd, x, s_nodes, Se, e16 / 8)
    assert loose.size - 1 == 8 and error(loose) <= 8 * e16
    assert tight.size - 1 in layers.LADDER and tight.size - 1 >= 48 and error(tight) <= e16 / 8


def test_smooth_in_state(table):
    """Within a run the layering is fixed in normalized depth, so the reflectances are smooth in the state: along a
    line, a polynomial fits them to rounding."""
    fwd = make_fwd(table)
    s_nodes = np.array([0.0, 0.5])
    edges = layers.depth_resolution_edges([0.0, 0.5, 1.0], 8.0, 8)
    x0, d = np.log([10.0, 8.0, 6.0, 8.0]), np.array([0.3, -0.2, 0.1, 0.5])
    t = np.linspace(-1e-3, 1e-3, 21)
    Y = np.array([np.asarray(fwd.forward(x0 + ti * d, s_nodes, edges)) for ti in t])
    residual = Y - np.polynomial.polynomial.polyval(t, np.polynomial.polynomial.polyfit(t, Y, 4)).T
    assert np.max(np.abs(residual)) <= 1e-10 * np.max(np.abs(Y))


def test_layering_correction(table):
    """The corrected forward is F_8(e) + F_4(e halved twice) - F_4(e), and so is its Jacobian."""
    s_nodes, x = np.array([0.0, 0.4]), np.log([9.0, 7.0, 6.0, 8.0])
    e = layers.depth_resolution_edges(np.r_[s_nodes, 1.0], 8.0, 6)
    hi, lo, G = make_fwd(table), make_fwd(table, NQuad=4), make_fwd(table, correction=(4, 2))
    fine = layers.halved(layers.halved(e))
    expected = hi.forward(x, s_nodes, e) + lo.forward(x, s_nodes, fine) - lo.forward(x, s_nodes, e)
    assert np.allclose(G.forward(x, s_nodes, e), expected, rtol=1e-12, atol=0)
    expected = hi.jacobian(x, s_nodes, e) + lo.jacobian(x, s_nodes, fine) - lo.jacobian(x, s_nodes, e)
    assert np.allclose(G.jacobian(x, s_nodes, e), expected, rtol=1e-10, atol=1e-14)
