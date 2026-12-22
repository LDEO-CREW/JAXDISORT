import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

import JAXDISORT  # noqa: F401  (enables float64)
from JAXDISORT import layers, retrieval_oe as roe, optics_table as ot, noise_model as nm, vocals_io as vio
from JAXDISORT.retrieval_oe import RetrievalForward

# ======================================================================================================
# Test Problem retrieval_oe: the forward model, estimation, node selection and diagnostics on a small configuration
# ======================================================================================================
# Two SWIR bands, 8 streams, a small Mie table (built here, so no data files are needed) and 4 views. The truth is in
# the forward's r_e^5-linear class, so a noise-free retrieval must recover it.

BANDS = [1.64, 2.13]          # one weakly and one strongly absorbing band
NQUAD = 8
NLEG_ALL = 160                # enough moments for a positive phase function up to size parameter ~115
RE_BOUNDS = (4.0, 10.0)
TAU_BOT = 5.0
R_TOP, R_BASE = 9.0, 6.5
S_NODES = np.array([0.0, 0.5])
SIGMA_EPS = 0.005             # independent observation error, reflectance
EPS = 0.1                     # layering tolerance of the retrievals
fine = lambda s_nodes, tau_bot: layers.depth_resolution_edges(np.append(s_nodes, 1.0), tau_bot, 64)   # observations


@pytest.fixture(scope="module")
def table():
    return ot.build_re_table(BANDS, RE_BOUNDS[0], RE_BOUNDS[1], 16, 0.10, n_radii=80, NLeg=NLEG_ALL, n_gl=384)


def make_fwd(table):
    return RetrievalForward(table, NQuad=NQUAD, NFourier=NQUAD, mu0=0.9, I0=1.0, phi0=0.0,
                            view_mu=np.linspace(0.9, 0.3, 4), view_phi=np.full(4, np.pi), albedo=0.06,
                            re_bounds=RE_BOUNDS, tau_bounds=(0.1, 60.0), n_gauss=2, band_batch=1, correction=None)


def truth_state(s_nodes=S_NODES):
    """Log state of the adiabat from R_TOP to R_BASE on the grid ``s_nodes``."""
    return np.log(np.append((R_BASE ** 5 + (R_TOP ** 5 - R_BASE ** 5) * (1.0 - s_nodes)) ** 0.2, [R_BASE, TAU_BOT]))


@pytest.fixture(scope="module")
def fwd(table):
    return make_fwd(table)


@pytest.fixture(scope="module")
def y_truth(fwd):
    return np.asarray(fwd.forward(truth_state(), S_NODES, fine(S_NODES, TAU_BOT)), float)


@pytest.fixture(scope="module")
def clim():
    """A climatology away from the truth, as a leave-one-flight-out one would be."""
    return dict(r_top_mean=9.0, r_top_std=2.0, r_base_mean=7.5, r_base_std=1.0, tau_bot_mean=6.5, tau_bot_std=3.0)


def Se_of(m):
    return SIGMA_EPS ** 2 * np.eye(m)


def test_forward_and_jacobian(fwd, y_truth):
    """Positive reflectances; the forward-mode Jacobian against central differences."""
    assert y_truth.shape == (fwd.m,) and np.all(y_truth > 0)
    x = truth_state()
    edges = fine(S_NODES, TAU_BOT)
    K = np.asarray(fwd.jacobian(x, S_NODES, edges))
    h = 1e-5
    for j in range(x.size):
        e = np.zeros(x.size)
        e[j] = h
        K_fd = (np.asarray(fwd.forward(x + e, S_NODES, edges)) - np.asarray(fwd.forward(x - e, S_NODES, edges))) / h / 2
        assert np.max(np.abs(K[:, j] - K_fd)) <= 1e-6 * np.max(np.abs(K_fd))


def test_forward_against_PythonicDISORT(table):
    """A homogeneous cloud at an r_e of the table, seen along views at two azimuths: the reflectances pi I / mu0 at the
    top that PythonicDISORT 2.0.3 gives for its optics (delta-M, the NT corrections, a Lambertian surface)."""
    import PythonicDISORT
    row, mu0 = 5, 0.7
    r = float(table["re_min"]) + row * float(table["dr"])
    mu, phi = np.array([0.9, 0.6, 0.3]), np.array([np.pi, 0.5, np.pi])
    fwd = RetrievalForward(table, NQuad=NQUAD, NFourier=NQUAD // 2, mu0=mu0, I0=1.0, phi0=0.0, view_mu=mu,
                           view_phi=phi, albedo=0.06, re_bounds=RE_BOUNDS, tau_bounds=(0.1, 60.0), n_gauss=2,
                           band_batch=1, correction=None)
    edges = np.array([0.0, 0.3, 1.0])
    y = np.asarray(fwd.forward(np.log([r, r, TAU_BOT]), np.zeros(1), edges)).reshape(len(BANDS), -1)
    for b in range(len(BANDS)):
        leg = np.tile(np.asarray(table["leg"])[b, row], (2, 1))
        leg[:, 0] = 1.0
        u = PythonicDISORT.pydisort(edges[1:] * TAU_BOT, np.full(2, np.asarray(table["omega"])[b, row]), leg, mu0, 1.0,
                                    0.0, NQUAD, f_arr=leg[:, NQUAD], NT_cor=True, BDRF=[0.06], interpolate_mu=True,
                                    NFourier=NQUAD // 2)[-1]
        np.testing.assert_allclose(y[b], [np.pi / mu0 * float(u(m, 0.0, p)) for m, p in zip(mu, phi)], rtol=1e-10)


def test_batched_forward(fwd, monkeypatch):
    """The campaign's forward, called by several threads at once on different grids and layerings, against the plain
    one: units grouped across profiles, groups larger than a call, padded calls."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import retrieval_campaign as rc
    monkeypatch.setattr(rc, "CALL_LAYERS", 40)
    batched = rc.BatchedForward(fwd)
    def check(case):
        n_nodes, n_layers, scale = case
        s = np.linspace(0.0, 1.0, n_nodes + 1)
        x, edges = truth_state(s[:-1]) + scale, layers.depth_resolution_edges(s, TAU_BOT, n_layers)
        re_vals, tau_bot = np.exp(x[:-1]), np.exp(x[-1])
        for name, args in (("forward", (x, s[:-1], edges)), ("jacobian", (x, s[:-1], edges)),
                           ("pool_jacobian", (re_vals, s, tau_bot, edges))):
            want = np.asarray(getattr(fwd, name)(*args))
            np.testing.assert_allclose(getattr(batched, name)(*args), want, rtol=1e-9, atol=1e-12, err_msg=name)
    cases = [(1, 8, 0.0), (1, 8, 0.01), (4, 8, -0.01), (4, 12, 0.0)]
    with ThreadPoolExecutor(len(cases)) as pool:
        list(pool.map(check, cases))


def test_priors(clim):
    x_a, Sa = roe.make_climatology_prior(S_NODES, clim)
    s = np.append(S_NODES, 1.0)
    adiabat = (clim["r_base_mean"] ** 5 + (clim["r_top_mean"] ** 5 - clim["r_base_mean"] ** 5) * (1 - s)) ** 0.2
    np.testing.assert_allclose(np.exp(x_a), np.append(adiabat, clim["tau_bot_mean"]))
    np.testing.assert_allclose(Sa, Sa.T)
    assert np.all(np.linalg.eigvalsh(Sa) > 0)
    # Relative standard deviations: those of the physical prior divided by its mean
    np.testing.assert_allclose(np.sqrt(Sa[0, 0]), clim["r_top_std"] / clim["r_top_mean"])
    np.testing.assert_allclose(np.sqrt(Sa[-1, -1]), clim["tau_bot_std"] / clim["tau_bot_mean"])
    # No correlation; correlation in resolution widths at the cloud's optical thickness
    np.testing.assert_allclose(roe.make_climatology_prior(S_NODES, clim, 0.0)[1], np.diag(np.diag(Sa)), atol=1e-15)
    Su = roe.make_climatology_prior(S_NODES, clim, 1.0, TAU_BOT)[1]
    u = np.log(layers.RES_A + layers.RES_B * s * TAU_BOT) / layers.RES_B
    d = np.sqrt(np.diag(Su))
    np.testing.assert_allclose((Su / np.outer(d, d))[:-1, :-1], np.exp(-np.abs(u[:, None] - u[None, :])), rtol=1e-6)
    # The flat prior: uninformative but for r_base, about the same mean
    x_f, Sf = roe.flat_prior(S_NODES, clim)
    np.testing.assert_allclose(x_f, x_a)
    np.testing.assert_allclose(Sf, np.diag(np.r_[np.full(S_NODES.size, roe.FLAT_SIGMA ** 2), Sa[-2, -2],
                                                 roe.FLAT_SIGMA ** 2]))


def test_veiled_core_knots():
    """The interface, then one resolution width apart, down to one width above the base; none within a width of it."""
    u = lambda t: np.log(layers.RES_A + layers.RES_B * np.asarray(t, float)) / layers.RES_B
    s = roe.veiled_core_knots(7.3, 40.0)
    du = np.diff(u(np.r_[s, 1.0] * 40.0))
    np.testing.assert_allclose(s[0] * 40.0, 7.3)
    np.testing.assert_allclose(du[:-1], 1.0)
    assert s.size == 2 and 1.0 <= du[-1] < 2.0
    assert roe.veiled_core_knots(7.3, 10.0).size == 0


def test_interface_depth(table):
    """Transport depth (1 - g) tau, g the first band's asymmetry factor at the cloud-top r_e."""
    re = np.linspace(table["re_min"], table["re_max"], table["n_re"])
    g = np.interp(R_TOP, re, np.asarray(table["leg"])[0, :, 1])
    assert 0.7 < g < 0.9
    np.testing.assert_allclose(roe.interface_depth(table, R_TOP, 0.69) * (1.0 - g), 0.69, rtol=1e-12)


def test_posterior_diagnostics():
    rng = np.random.default_rng(1)
    K = rng.standard_normal((8, 4))
    post = roe.posterior_diagnostics(K, np.diag([4.0, 4.0, 1.0, 25.0]), 0.01 * np.eye(8))
    assert 0.0 < post.dofs <= 4 and post.sic > 0.0
    assert np.all(np.linalg.eigvalsh(post.S_hat) > 0)
    assert np.all((post.data_fraction >= 0.0) & (post.data_fraction <= 1.0))
    d = roe.dofs_by_component(post, 2)
    np.testing.assert_allclose(d["profile"] + d["r_base"] + d["tau_bot"], post.dofs, rtol=1e-12)


def test_lm_recovers_truth(fwd, y_truth, clim):
    x_a, Sa = roe.make_climatology_prior(S_NODES, clim)
    s_edges = roe.choose_layering(fwd, x_a, S_NODES, Se_of(fwd.m), EPS)
    res = roe.gauss_newton_oe(fwd, y_truth, S_NODES, s_edges, x_a, Sa, Se_of(fwd.m), eps=EPS, n_iter=10, lm=1e-2,
                              xtol=1e-4)
    assert res.converged and res.chi2 < 0.1 * fwd.m and res.layering_error <= EPS
    r_nodes, r_base, tau_bot = (np.atleast_1d(np.asarray(v)) for v in fwd.split(res.x, S_NODES.size))
    np.testing.assert_allclose(r_nodes[0], R_TOP, rtol=0.03)                    # the prior pulls it a little
    assert abs(float(tau_bot[0]) - TAU_BOT) < 0.3
    assert all(b < a for a, b in zip(res.cost_history, res.cost_history[1:]))     # monotone descent


def test_checkpoint_resume(fwd, y_truth, clim, tmp_path):
    """An interrupted and resumed run equals an uninterrupted one bit for bit."""
    x_a, Sa = roe.make_climatology_prior(S_NODES, clim)
    kw = dict(eps=np.inf, n_iter=6, lm=1e-2, xtol=1e-12)
    edges = layers.depth_resolution_edges(np.append(S_NODES, 1.0), TAU_BOT, 16)
    ref = roe.gauss_newton_oe(fwd, y_truth, S_NODES, edges, x_a, Sa, Se_of(fwd.m), **kw)
    ck = str(tmp_path / "lm")
    roe.gauss_newton_oe(fwd, y_truth, S_NODES, edges, x_a, Sa, Se_of(fwd.m), checkpoint_path=ck, **dict(kw, n_iter=3))
    assert os.path.exists(f"{ck}_L16.ckpt.npz")
    res = roe.gauss_newton_oe(fwd, y_truth, S_NODES, edges, x_a, Sa, Se_of(fwd.m), checkpoint_path=ck, **kw)
    np.testing.assert_array_equal(ref.x, res.x)


def test_newton_decrement_stop(fwd, y_truth, clim):
    """The tight stop: at the returned state the Newton decrement, the distance to the minimum of the quadratic model
    in posterior standard deviations, is at most ntol."""
    x_a, Sa = roe.make_climatology_prior(S_NODES, clim)
    Se = Se_of(fwd.m)
    edges = layers.depth_resolution_edges(np.append(S_NODES, 1.0), TAU_BOT, 16)
    res = roe.gauss_newton_oe(fwd, y_truth, S_NODES, edges, x_a, Sa, Se, eps=np.inf, n_iter=20, lm=1e-2, xtol=None,
                              cost_rtol=None, ntol=1e-3)
    g = res.K.T @ np.linalg.solve(Se, res.y - res.Fx) - np.linalg.solve(Sa, res.x - x_a)
    assert res.converged and np.sqrt(g @ roe.posterior_diagnostics(res.K, Sa, Se).S_hat @ g) <= 1e-3


def test_layering_at_the_solution(fwd, y_truth, clim):
    """A retrieval started on too coarse a layering halves every layer until the layering error at its solution meets
    eps; for a good fit the full first-order bias (layering_shift) is close to it."""
    x_a, Sa = roe.make_climatology_prior(S_NODES, clim)
    Se = Se_of(fwd.m)
    edges = layers.depth_resolution_edges(np.append(S_NODES, 1.0), TAU_BOT, 2)
    res = roe.gauss_newton_oe(fwd, y_truth, S_NODES, edges, x_a, Sa, Se, eps=0.01, n_iter=10, lm=1e-2, xtol=1e-6)
    assert res.s_edges.size - 1 > 2 and res.layering_error <= 0.01 and res.chi2 < 0.1 * fwd.m
    coarse = roe.gauss_newton_oe(fwd, y_truth, S_NODES, edges, x_a, Sa, Se, eps=np.inf, n_iter=10, lm=1e-2, xtol=1e-6)
    assert 0.5 < roe.layering_shift(fwd, coarse) / coarse.layering_error < 2.0


def test_two_point_retrieval(fwd, y_truth, clim):
    """The truth is an adiabat: the two-point retrieval fits it, after a tau_bot pre-retrieval near the truth, and its
    solution carried onto a multi-point grid is the same profile."""
    tau_pre, sigma = roe.retrieve_tau_bot(fwd, y_truth, Se_of(fwd.m), clim, S_NODES, EPS)
    assert abs(tau_pre - TAU_BOT) < 1.0 and sigma > 0
    res, tau0, _ = roe.retrieve_two_point(fwd, y_truth, Se_of(fwd.m), clim, eps=EPS, n_iter=10, lm=1e-2,
                                          xtol=1e-4)
    assert res.x.shape == (3,) and res.chi2 < 0.1 * fwd.m
    r_top, _, tau_bot = (float(np.ravel(v)[0]) for v in fwd.split(res.x, 1))
    np.testing.assert_allclose([r_top, tau_bot], [R_TOP, TAU_BOT], rtol=0.03)
    x_multi = roe.remap_state(fwd, res.x, roe.TWO_POINT, S_NODES)
    tau = np.linspace(0.0, tau_bot, 7)
    np.testing.assert_allclose(fwd.profile(x_multi, S_NODES, tau), fwd.profile(res.x, roe.TWO_POINT, tau), rtol=1e-12)


def test_pool(fwd, clim):
    """The pool's reduced Jacobian equals the Jacobian of the retrieval on its nodes."""
    x2 = truth_state(roe.TWO_POINT)
    pool = roe.candidate_pool(fwd, x2, roe.TWO_POINT, roe.resolution_candidates(roe.TWO_POINT, TAU_BOT), Se_of(fwd.m),
                              0.01)                                     # Layered finely: the test is of the algebra
    assert pool.s[0] == 0.0 and pool.s[-1] == 1.0 and pool.K.shape == (fwd.m, pool.s.size + 1)
    sel = np.array([0, 2])
    K_direct = np.asarray(fwd.jacobian(roe.remap_state(fwd, x2, roe.TWO_POINT, pool.s[sel]), pool.s[sel],
                                       fine(pool.s[sel], TAU_BOT)))
    # Equal up to the layering, which differs between the pool's knots and the grid's
    assert np.max(np.abs(roe.reduced_jacobian(pool, sel) - K_direct)) <= 2e-3 * np.max(np.abs(K_direct))


@pytest.fixture(scope="module")
def fwd4():
    """Four bands at 12 views and 1 % noise: enough information that a kinked C-shape can reject the adiabat."""
    table = ot.build_re_table([0.86, 1.64, 2.13, 3.7], RE_BOUNDS[0], RE_BOUNDS[1], 16, 0.10, n_radii=80,
                              NLeg=NLEG_ALL, n_gl=384)
    return RetrievalForward(table, NQuad=NQUAD, NFourier=NQUAD, mu0=0.9, I0=1.0, phi0=0.0,
                            view_mu=np.linspace(0.95, 0.3, 12), view_phi=np.full(12, np.pi), albedo=0.06,
                            re_bounds=RE_BOUNDS, tau_bounds=(0.1, 60.0), n_gauss=2, band_batch=1, correction=None)


def test_hybrid(fwd4, clim):
    """The hybrid's test at the two-point retrieval of a kinked C-shape (the adiabat above, r_e lowered by ``drop`` at
    the top, r_e^5-linear between): the adiabat does not fire it; a 20 % C fires the insertion criterion alone; a 50 %
    C fires the chi2 gate. Greedy adds at each step the candidate that most raises the DOFS."""
    prior = lambda g: roe.make_climatology_prior(g, clim)
    tau_c = 1.0
    r_c = (R_BASE ** 5 + (R_TOP ** 5 - R_BASE ** 5) * (1 - tau_c / TAU_BOT)) ** 0.2
    for drop, gate, rule2 in ((0.0, False, False), (0.2, False, True), (0.5, True, True)):
        s_c = np.array([0.0, tau_c / TAU_BOT])
        y = np.asarray(fwd4.forward(np.log([r_c * (1 - drop), r_c, R_BASE, TAU_BOT]), s_c, fine(s_c, TAU_BOT)))
        Se = np.diag((0.01 * y) ** 2)
        res, _, _ = roe.retrieve_two_point(fwd4, y, Se, clim, eps=EPS, n_iter=12, lm=1e-2, xtol=2e-4,
                                           cost_rtol=1e-4)
        s_cand = roe.resolution_candidates(roe.TWO_POINT, float(np.exp(res.x[-1])))
        pool = roe.candidate_pool(fwd4, res.x, roe.TWO_POINT, s_cand, Se, EPS)
        test = roe.hybrid_test(pool, s_cand, y, res.Fx, Se, prior, 3, False)
        assert (test["gate"], test["rule2"], test["fire"]) == (gate, rule2, gate or rule2), (drop, test)

    sel, info = roe.greedy_nodes(pool, Se, prior)
    F = pool.K.T @ np.linalg.solve(Se, pool.K)
    dofs = lambda s: roe._dofs(roe.node_transform(pool, s).T @ F @ roe.node_transform(pool, s), prior(pool.s[s])[1])
    assert sel[0] == 0 and sel.size > 1 and len(info["gains"]) == sel.size - 1
    for step in range(1, len(info["order"])):
        before = sorted(info["order"][:step])
        best = max((j for j in range(1, pool.s.size - 1) if j not in before), key=lambda j: dofs(sorted(before + [j])))
        assert info["order"][step] == best
        assert abs(info["gains"][step - 1] - (dofs(sorted(before + [best])) - dofs(before))) < 1e-12


def test_curvature_penalty(fwd, y_truth, clim):
    """lambda = 0 is the unpenalized solve; the penalty vanishes on every adiabat; lambda > 0 straightens a kink."""
    s3 = np.array([0.0, 0.3, 0.6])
    x_a, Sa = roe.make_climatology_prior(s3, clim)
    s_profile = np.append(s3, 1.0)
    L2 = roe._second_difference_operator(s_profile)
    LW = np.sqrt(0.5 * (s_profile[2:] - s_profile[:-2]))[:, None] * L2
    for r_top, r_base, tau_bot in ((9.0, 6.5, 5.0), (12.0, 4.0, 30.0)):
        adiabat = np.log(np.append((r_base ** 5 + (r_top ** 5 - r_base ** 5) * (1 - s3)) ** 0.2, [r_base, tau_bot]))
        assert np.max(np.abs(roe._curvature_residual(adiabat, LW, 4, 1.0)[0])) < 1e-12
    kw = dict(eps=np.inf, n_iter=8, lm=1e-2, xtol=1e-6)
    x0 = roe.remap_state(fwd, truth_state(), S_NODES, s3)
    kinked = x0.copy()
    kinked[1] += 0.1                                                    # a kink at s = 0.3
    y = np.asarray(fwd.forward(kinked, s3, fine(s3, TAU_BOT)))
    edges = layers.depth_resolution_edges(np.append(s3, 1.0), TAU_BOT, 16)
    plain = roe.gauss_newton_oe(fwd, y, s3, edges, x_a, Sa, Se_of(fwd.m), x0=x0, **kw)
    zero = roe.gauss_newton_oe(fwd, y, s3, edges, x_a, Sa, Se_of(fwd.m), x0=x0, curvature_lambda=0.0, **kw)
    np.testing.assert_array_equal(plain.x, zero.x)
    smooth = roe.gauss_newton_oe(fwd, y, s3, edges, x_a, Sa, Se_of(fwd.m), x0=x0, curvature_lambda=100.0, **kw)
    kink = lambda x: abs(float(roe._curvature_residual(x, LW, 4, 1.0)[0][0]))
    assert kink(smooth.x) < kink(plain.x)


def test_best_fit_adiabatic():
    s = np.linspace(0.0, 1.0, 40)
    adiabat = (R_BASE ** 5 + (R_TOP ** 5 - R_BASE ** 5) * (1.0 - s)) ** 0.2
    fit = roe.best_fit_adiabatic(s, adiabat, TAU_BOT)
    assert fit["success"] and fit["w1"] < 1e-5
    np.testing.assert_allclose([fit["r_top"], fit["r_base"]], [R_TOP, R_BASE], rtol=1e-4)
    assert abs(roe.wasserstein_tau(adiabat, s * TAU_BOT, fit["re_fit"], s * TAU_BOT) - fit["w1"]) < 1e-8


def test_release_compiled(fwd, y_truth):
    fwd.release_compiled()
    assert fwd._fwd_jit is None and fwd._jac_jit is None
    np.testing.assert_allclose(np.asarray(fwd.forward(truth_state(), S_NODES, fine(S_NODES, TAU_BOT))), y_truth,
                               rtol=1e-12)


def test_truth_bundle(tmp_path):
    """The truth bundle stands in for the flight netCDFs, index for index."""
    mk = lambda n, fl: vio.CloudProfile(tau=np.linspace(0.0, 4.0 + n, n), r_e=np.linspace(10.0, 6.0, n),
                                        v_eff=np.full(n, 0.03), altitude=np.linspace(900.0, 600.0, n),
                                        total_Nc=np.full(n, 150.0), lwc=np.linspace(0.5, 0.1, n), flight=fl)
    profiles = [None, mk(6, "RF01"), mk(9, "RF02")]
    vio.save_profiles(profiles, tmp_path / "truths.npz")
    back = vio.load_all_profiles(tmp_path / "truths.npz")
    assert len(back) == 3 and not np.isfinite(back[0].tau_bot)
    for a, b in zip(profiles[1:], back[1:]):
        assert a.flight == b.flight
        for f in ("tau", "r_e", "v_eff", "altitude", "total_Nc", "lwc"):
            np.testing.assert_array_equal(getattr(a, f), getattr(b, f))
    clim = vio.vocals_climatology(back, exclude_flight="RF02")
    assert clim["n"] == 1 and clim["flights"] == ["RF01"]


def test_noise_models():
    nb, nv = 3, 4
    y = np.random.default_rng(2).uniform(0.05, 0.6, nb * nv)
    np.testing.assert_allclose(nm.independent().Se(y), np.diag((0.02 * y) ** 2 + 1e-6))
    m = nm.band_calibrated(k_band=0.02, k_rand=0.005, floor=1e-3)
    Se = m.Se(y, n_bands=nb)
    np.testing.assert_allclose(Se, Se.T)
    assert np.all(np.linalg.eigvalsh(Se) > 0)
    np.testing.assert_allclose(np.sqrt(np.diag(Se)), m.sigma(y))
    b, _ = nm.band_major_layout(y.size, nb)
    same_band = b[:, None] == b[None, :]
    off = ~np.eye(y.size, dtype=bool)
    np.testing.assert_allclose(Se[off & same_band], (0.02 ** 2 * np.outer(y, y))[off & same_band])
    assert np.all(Se[~same_band] == 0.0)
    with pytest.raises(ValueError):
        m.Se(y)
    assert np.isclose(m.cov(np.array([0.3, 0.3]), band=[0, 0], view=[1, 1])[0, 1], (0.02 * 0.3) ** 2)
    assert nm.from_spec("band") == m and nm.from_spec("band:0.03:0.01").k_band == 0.03
    assert nm.from_spec("independent:0.02") == nm.independent()
    with pytest.raises(ValueError):
        nm.from_spec("gaussian")
    np.testing.assert_allclose(m.sigma_independent(y), np.sqrt((0.005 * y) ** 2 + 1e-6))
    t3 = nm.three_level()
    S3 = t3.Se(y, n_bands=nb)
    assert np.all(np.linalg.eigvalsh(S3) > 0) and np.all(S3 > 0)
    np.testing.assert_allclose(S3[0, nv], (t3.k_all ** 2 + t3.k_view ** 2) * y[0] * y[nv])
