"""The retrieval of one VOCALS-REx profile, by index (`docs/RETRIEVAL.md`).

Usage: retrieval_worker.py <index> <out_prefix>

Writes ``<out_prefix>_2pt.npz/.json``, the two-point retrieval; ``<out_prefix>_A.npz/.json``, the hybrid's result (the
multi-point retrieval on greedy's nodes if the hybrid test fires, else the two-point retrieval, marked ``same_as``),
with the test, the candidate pool and greedy's selection; and ``<out_prefix>.json``, the run's record.

Stages: the v_e error term (optional); the tau_bot pre-retrieval; the two-point retrieval; the hybrid test and greedy
selection on the pool at its solution; the multi-point retrieval (section Estimation and Node selection). Each
retrieval runs to the campaign stop, then on to the tight stop, and its layering is checked at its start, at its
solution and, in full, at the stage's answer (section Forward). A finished stage is not recomputed unless it was
written under another configuration, and an interrupted retrieval resumes from its checkpoint.

Env:
  VOCALS_DATA, OPTICS_CACHE, RADIANCE_CACHE  the data (osse_config)
  OSSE_NOISE                the error model (osse_config.NOISE_SPEC)
  NOISE_SEED                adds one realization of it to the radiances; unset: noise-free
  RETRIEVAL_OPTICS_CACHE    the retrieval's optics table, where it differs from the truth's (another v_e)
  VE_ERROR_TABLE, VE_ERROR_SIGMA  the v_e error term: an optics table at another v_e, and the v_e uncertainty
  PRIOR                     the prior: "s:<l>" or "u:<l>", the climatology with correlation length <l> in normalized
                            depth or in resolution widths (0: none); "flat", uninformative but for r_base (default
                            "u:2"; section Prior)
  VC_DEPTH                  the transport depth of the veiled core's interface (default 1; "none": no core knots); its
                            knots (the interface and one per resolution width below it) replace the candidates there
                            and within a step above it (section Node selection)
  CURVATURE_LAMBDA          the curvature penalty of the multi-point retrieval (default 0: off)
  JAX_COMPILATION_CACHE_DIR JAX's persistent compilation cache, shared by the workers (default: jax_cache beside the
                            outputs; empty: off)
  PIN_CORES, CORE_SLOT_DIR  core pinning (runtime_setup)
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if __name__ == "__main__":                                                              # Read by JAX
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(Path(sys.argv[2]).resolve().parent / "jax_cache"))
from JAXDISORT import runtime_setup                                                    # noqa: E402
runtime_setup.setup()                                                                   # Before JAX computes
from JAXDISORT import layers, optics_table as ot, osse_config as oc, retrieval_oe as roe, vocals_io as vio   # noqa

RETRIEVAL_OPTICS_CACHE = os.environ.get("RETRIEVAL_OPTICS_CACHE")
OPTICS = RETRIEVAL_OPTICS_CACHE or str(oc.OPTICS_CACHE)        # The table the retrieval assumes
VE_ERROR_TABLE = os.environ.get("VE_ERROR_TABLE")
VE_ERROR_SIGMA = float(os.environ["VE_ERROR_SIGMA"]) if os.environ.get("VE_ERROR_SIGMA") else None
if bool(VE_ERROR_TABLE) != (VE_ERROR_SIGMA is not None):
    raise SystemExit("VE_ERROR_TABLE and VE_ERROR_SIGMA go together")
NOISE_SEED = int(os.environ["NOISE_SEED"]) if os.environ.get("NOISE_SEED") else None
PRIOR = os.environ.get("PRIOR") or "u:2"
VC_DEPTH = None if os.environ.get("VC_DEPTH") == "none" else float(os.environ.get("VC_DEPTH") or 1.0)
CURVATURE_LAMBDA = float(os.environ.get("CURVATURE_LAMBDA") or 0.0)
NOISE = oc.noise()
GN_KW = dict(n_iter=12, lm=1e-2, xtol=2e-3, cost_rtol=0.01, verbose=__name__ == "__main__")    # The campaign stop
# The tight stop: the Newton decrement, at a third of the layering tolerance (section Estimation)
TIGHT = dict(GN_KW, n_iter=20, xtol=None, cost_rtol=None, ntol=oc.LAYER_EPS / 3)
S_DENSE = np.linspace(0.0, 1.0, 50)            # Normalized depths of the stored dense profiles
TAU_BOT_OK = (0.3, 100.0)                      # Profiles outside are segmentation artifacts


def config_key(index):
    """Everything a stored stage depends on: a stage stored under another key is recomputed."""
    optics = Path(RETRIEVAL_OPTICS_CACHE).name if RETRIEVAL_OPTICS_CACHE else "self"
    return (f"v4|sig{oc.signature()[1]}|idx{index}|opt{optics}|noise{oc.NOISE_SPEC}|seed{NOISE_SEED}|prior{PRIOR}"
            f"|vc{VC_DEPTH}|curv{CURVATURE_LAMBDA}|eps{oc.LAYER_EPS}|gauss{oc.N_GAUSS}|corr{oc.LAYER_CORRECTION}"
            + (f"|ve{VE_ERROR_SIGMA}:{Path(VE_ERROR_TABLE).name}" if VE_ERROR_TABLE else ""))


def priors(clim, tau_bot):
    """The builders ``grid -> (x_a, Sa)`` of the retrieval's prior and of greedy's, at the cloud's optical thickness
    ``tau_bot`` (for correlations in resolution widths): the same, but for the flat prior, where greedy measures what
    the data determine against the uncorrelated climatology (section Node selection)."""
    if PRIOR == "flat":
        return (lambda g: roe.flat_prior(g, clim)), (lambda g: roe.make_climatology_prior(g, clim, 0.0))
    coord, ell = PRIOR.split(":")
    build = lambda g: roe.make_climatology_prior(g, clim, float(ell), tau_bot if coord == "u" else None)
    return build, build


def retrieve(fwd, y, Se, grid, x_a, Sa, x0, out_prefix, tag, curvature_lambda):
    """One retrieval on ``grid``: to the campaign stop, then on to the tight stop, on the layering chosen at ``x0`` and
    held; at the answer, the full first-order layering bias (`retrieval_oe.layering_shift`), and while it exceeds the
    tolerance the tight stop rerun on the layer count it predicts (section Forward). Returns both results and that
    bias."""
    kw = dict(curvature_lambda=curvature_lambda, eps=oc.LAYER_EPS)
    s_edges = roe.choose_layering(fwd, x0, grid, Se, oc.LAYER_EPS)
    stop = roe.gauss_newton_oe(fwd, y, grid, s_edges, x_a, Sa, Se, x0=x0, checkpoint_path=f"{out_prefix}_{tag}",
                               **kw, **GN_KW)
    tight = roe.gauss_newton_oe(fwd, y, grid, stop.s_edges, x_a, Sa, Se, x0=stop.x,
                                checkpoint_path=f"{out_prefix}_{tag}_tight", **kw, **TIGHT)
    while (shift := roe.layering_shift(fwd, tight)) > oc.LAYER_EPS:
        n = layers.tier(tight.s_edges.size - 1, shift, oc.LAYER_EPS, tight.s_edges.size)
        print(f"    layering bias {shift:.3f} on {tight.s_edges.size - 1} layers: {n} layers", flush=True)
        s_edges = layers.depth_resolution_edges(np.append(grid, 1.0), float(np.exp(tight.x[-1])), n)
        tight = roe.gauss_newton_oe(fwd, y, grid, s_edges, x_a, Sa, Se, x0=tight.x,
                                    checkpoint_path=f"{out_prefix}_{tag}_tight", **kw, **TIGHT)
    return stop, tight, shift


def sidecar_of(fwd, res, stop, shift, truth, index, stage, curvature_lambda):
    """The sidecar of one retrieval (the tight result ``res``; ``stop`` at the campaign stop; ``shift``, the full
    layering bias at the answer) and its summary."""
    grid = np.asarray(res.tau_nodes, float)
    k = grid.size
    post = roe.posterior_diagnostics(res.K, res.Sa, res.Se)
    dby = roe.dofs_by_component(post, k)
    r_nodes, r_base, tau_bot = (np.asarray(v, float) for v in fwd.split(res.x, k))
    r_base, tau_bot = float(r_base), float(tau_bot)
    re_ours = fwd.profile(res.x, grid, S_DENSE * tau_bot)
    re_truth = np.interp(S_DENSE, truth.tau / truth.tau_bot, truth.r_e)
    w1 = roe.wasserstein_tau(re_truth, S_DENSE * truth.tau_bot, re_ours, S_DENSE * tau_bot)
    adia = roe.best_fit_adiabatic(S_DENSE, re_truth, truth.tau_bot)
    fwd.release_compiled()
    lwp = dict(lwp_ours=float(2 / 3 * np.trapezoid(re_ours, S_DENSE * tau_bot)),
               lwp_adia=float(2 / 3 * np.trapezoid(adia["re_fit"], S_DENSE * truth.tau_bot)),
               lwp_truth_z=float(abs(np.trapezoid(truth.lwc, truth.altitude))),
               lwp_truth_tau=float(2 / 3 * np.trapezoid(truth.r_e, truth.tau)))
    sidecar = dict(
        index=index, flight=truth.flight, config=stage, s_grid=grid, k=k,
        x_hat_log=res.x, x_a_log=res.x_a, K_log=res.K, Sa_log=res.Sa, S_hat_log=post.S_hat, A_log=post.A,
        error_log=post.error, data_fraction=post.data_fraction, dofs=post.dofs, sic=post.sic,
        dofs_profile=dby["profile"], dofs_r_base=dby["r_base"], dofs_tau_bot=dby["tau_bot"],
        dofs_profile_nodes=dby["profile_nodes"], Se=res.Se, noise=oc.NOISE_SPEC, y=res.y, Fx=res.Fx,
        re_nodes_ret=r_nodes, r_base_ret=r_base, tau_bot_ret=tau_bot,
        s_dense=S_DENSE, re_ours_dense=re_ours, re_truth_dense=re_truth, re_adia_dense=adia["re_fit"],
        adia_r_top=adia["r_top"], adia_r_base=adia["r_base"],
        truth_tau=truth.tau, truth_re=truth.r_e, truth_lwc=truth.lwc, truth_altitude=truth.altitude,
        truth_tau_bot=truth.tau_bot, truth_r_base=truth.r_base, truth_r_top=truth.r_top,
        converged=res.converged, n_gn=len(res.cost_history), cost_history=res.cost_history, chi2=res.chi2,
        chi2_red=res.chi2 / res.y.size, x_stop_log=stop.x, chi2_stop=stop.chi2, n_gn_stop=len(stop.cost_history),
        curvature_lambda=curvature_lambda, n_gauss=oc.N_GAUSS, layer_eps=oc.LAYER_EPS, s_edges=res.s_edges,
        n_layers=res.s_edges.size - 1, layering_error=res.layering_error, layering_shift=shift, **lwp)
    mon = dict(config=stage, k=k, converged=bool(res.converged), n_gn=len(res.cost_history),
               n_gn_stop=len(stop.cost_history), chi2=round(res.chi2, 3), chi2_stop=round(stop.chi2, 3),
               tau_bot_ret=round(tau_bot, 3), tau_bot_truth=round(truth.tau_bot, 3),
               r_top_ret=round(float(r_nodes[0]), 3), r_base_ret=round(r_base, 3),
               pct_w1=round(100 * w1 / truth.tau_bot, 4), w1_adia=round(adia["w1"], 4),
               dofs=round(post.dofs, 3), sic=round(post.sic, 3), layering_error=round(res.layering_error, 4),
               layering_shift=round(shift, 4), n_layers=res.s_edges.size - 1,
               **{key: round(v, 2) for key, v in lwp.items()})
    return sidecar, mon


def _persist(out_prefix, tag, sidecar, mon):
    """Writes a stage atomically (the .npz marks it finished) and removes its checkpoints."""
    for ext, write in ((".npz", lambda f: np.savez(f, **sidecar)),
                       (".json", lambda f: f.write(json.dumps(mon).encode()))):
        tmp = f"{out_prefix}_{tag}{ext}.tmp{os.getpid()}"
        with open(tmp, "wb") as f:
            write(f)
        os.replace(tmp, f"{out_prefix}_{tag}{ext}")
    for ckpt in Path(out_prefix).parent.glob(f"{Path(out_prefix).name}_{tag}_*L*.ckpt.npz"):
        ckpt.unlink(missing_ok=True)


def _persisted(out_prefix, tag, cfg):
    """The sidecar and summary of a stage stored under ``cfg``, else ``(None, None)``."""
    npz, js = Path(f"{out_prefix}_{tag}.npz"), Path(f"{out_prefix}_{tag}.json")
    if npz.exists() and js.exists():
        z = dict(np.load(npz))
        if str(z["cfg"]) == cfg:
            return z, json.loads(js.read_text())
        print(f"    {npz.name} was written under another configuration: recomputed", flush=True)
    return None, None


def forward_of(table_path):
    """The retrieval's forward model on the optics table at ``table_path``."""
    return oc.build_forward(oc.bands_of(ot.load_table(table_path)), "retrieval")


def main(index, out_prefix, forward_of):
    profiles = vio.load_all_profiles(oc.VOCALS_DATA)
    truth = profiles[index]
    cfg = config_key(index)
    rec = dict(index=index, flight=truth.flight, cfg=cfg, noise=oc.NOISE_SPEC, noise_seed=NOISE_SEED,
               prior=PRIOR, vc_depth=VC_DEPTH, curvature_lambda=CURVATURE_LAMBDA)
    t0 = time.time()
    log = lambda msg: print(f"[{index}] {msg} [{time.time() - t0:.0f}s]", flush=True)
    try:
        if not (TAU_BOT_OK[0] <= truth.tau_bot <= TAU_BOT_OK[1]) or truth.tau.size < 5:
            raise ValueError(f"degenerate profile (tau_bot {truth.tau_bot:.2f}, {truth.tau.size} samples)")
        clim = vio.vocals_climatology(profiles, exclude_flight=truth.flight)
        z2, mon2 = _persisted(out_prefix, "2pt", cfg)
        zA, monA = _persisted(out_prefix, "A", cfg)
        if zA is None:
            # The forward, the observation and its error covariance
            table = ot.load_table(RETRIEVAL_OPTICS_CACHE) if RETRIEVAL_OPTICS_CACHE else oc.load_optics(oc.OPTICS_CACHE)
            fwd = forward_of(OPTICS)
            radiance = oc.load_radiance(oc.RADIANCE_CACHE, index)
            if abs(float(radiance["tau_bot"]) - truth.tau_bot) > 1e-6:
                raise ValueError("the radiance cache and the truth profiles disagree")
            y = oc.select_retrieval_views(radiance["y"])
            if NOISE_SEED is not None:
                y = NOISE.sample(y, seed=1000 * NOISE_SEED + index, n_bands=oc.NB)
            Se = NOISE.Se(y, n_bands=oc.NB)
            rec.update(truth_tol=radiance["truth_tol"], retrieval_v_eff=float(table["v_eff"]))
            extra, tau_pre = {}, None               # The v_e error term's fields
            if VE_ERROR_TABLE:
                # The v_e error term (section Error model): K_ve by the difference to the table at another v_e, at
                # the climatological adiabat with the pre-retrieved tau_bot
                tau_pre = roe.retrieve_tau_bot(fwd, y, Se, clim, roe.TWO_POINT, oc.LAYER_EPS)
                table_ve = ot.load_table(VE_ERROR_TABLE)
                fwd_ve = forward_of(VE_ERROR_TABLE)
                x = roe.make_climatology_prior(roe.TWO_POINT, dict(clim, tau_bot_mean=tau_pre[0]))[0]
                s_edges = roe.choose_layering(fwd, x, roe.TWO_POINT, Se, oc.LAYER_EPS)
                Se_ve, K_ve = roe.parameter_error_cov(
                    fwd.forward(x, roe.TWO_POINT, s_edges), fwd_ve.forward(x, roe.TWO_POINT, s_edges),
                    float(table_ve["v_eff"]) - float(table["v_eff"]), VE_ERROR_SIGMA)
                fwd_ve.release_compiled()
                extra.update(Se_noise=Se, Se_ve=Se_ve, K_ve=K_ve, ve_error_sigma=VE_ERROR_SIGMA)
                chi2_ve = round(float(K_ve @ np.linalg.solve(Se, K_ve)) * VE_ERROR_SIGMA ** 2, 2)
                rec["ve_error_chi2_of_one_sigma"] = chi2_ve
                Se = Se + Se_ve
                log(f"v_e error term: a one-sigma v_e change is chi2 {chi2_ve} under the noise")

            # 1. The two-point retrieval
            if z2 is None:
                if tau_pre is None:
                    tau_pre = roe.retrieve_tau_bot(fwd, y, Se, clim, roe.TWO_POINT, oc.LAYER_EPS)
                x_a, Sa = priors(clim, tau_pre[0])[0](roe.TWO_POINT)
                x0 = roe.make_climatology_prior(roe.TWO_POINT, dict(clim, tau_bot_mean=tau_pre[0]))[0]
                stop, res, shift = retrieve(fwd, y, Se, roe.TWO_POINT, x_a, Sa, x0, out_prefix, "2pt", 0.0)
                z2, mon2 = sidecar_of(fwd, res, stop, shift, truth, index, "2pt", 0.0)
                z2.update(extra, cfg=cfg, tau_bot_pre=tau_pre[0], sigma_tau_pre=tau_pre[1])
                mon2["tau_bot_pre"] = round(tau_pre[0], 3)
                _persist(out_prefix, "2pt", z2, mon2)
            log(f"two-point: chi2 {mon2['chi2']:.2f}, pct_w1 {mon2['pct_w1']:.3f}, tau_bot {mon2['tau_bot_ret']} "
                f"(truth {truth.tau_bot:.3f})")

            # 2. The hybrid: the test, then greedy's nodes, on the pool at the two-point solution (section Node
            # selection)
            x2 = np.asarray(z2["x_hat_log"], float)
            tau2 = float(np.exp(x2[-1]))
            prior, select = priors(clim, tau2)
            s_cand, s_vc = roe.resolution_candidates(roe.TWO_POINT, tau2), np.zeros(0)
            if VC_DEPTH is not None:
                # The veiled core's knots replace the candidates below its interface and the last above it (within a
                # step of the interface); greedy picks the knots above it, and the veiled core's are added after its
                # selection
                s_vc = roe.veiled_core_knots(roe.interface_depth(oc.bands_of(table), float(np.exp(x2[0])), VC_DEPTH),
                                             tau2)
                if s_vc.size:
                    s_cand = np.r_[s_cand[s_cand < s_vc[0]][:-1], s_vc]
            pool = roe.candidate_pool(fwd, x2, roe.TWO_POINT, s_cand, Se, oc.LAYER_EPS)
            test = roe.hybrid_test(pool, s_cand, y, z2["Fx"], Se, prior, x2.size, NOISE_SEED is not None)
            sel, info = roe.greedy_nodes(pool, Se, select)
            sel = np.union1d(sel, [int(np.argmin(np.abs(pool.s - v))) for v in s_vc]).astype(int)
            grid = pool.s[sel]
            log(f"hybrid test: chi2 {test['chi2']:.2f} (gate {test['chi2_threshold']:.2f}), best insertion dchi2 "
                f"{test['dchi2_max']:.2f} at tau {test['s_star'] * pool.tau_bot:.2f}: "
                f"{'fires' if test['fire'] else 'does not fire'}; greedy nodes at tau "
                f"{np.round(grid * pool.tau_bot, 2)}")
            hybrid = dict(cfg=cfg, x_2pt_log=x2, chi2_2pt=float(z2["chi2"]), hybrid_fire=test["fire"],
                          hybrid_gate=test["gate"], hybrid_chi2_threshold=test["chi2_threshold"],
                          hybrid_rule2=test["rule2"], hybrid_dchi2=test["dchi2"], hybrid_s_cand=s_cand,
                          hybrid_s_star=test["s_star"], hybrid_dchi2_max=test["dchi2_max"], pool_s=pool.s,
                          pool_re=pool.re, pool_K=pool.K, pool_tau_bot=pool.tau_bot, s_grid_selected=grid,
                          select_order=info["order"], select_gains=info["gains"], select_dofs_path=info["dofs_path"],
                          s_veiled_core=s_vc)

            # 3. The multi-point retrieval, if the test fired and greedy found a node
            if test["fire"] and grid.size > 1:
                x_a, Sa = prior(grid)
                stop, res, shift = retrieve(fwd, y, Se, grid, x_a, Sa, roe.remap_state(fwd, x2, roe.TWO_POINT, grid),
                                            out_prefix, "A", CURVATURE_LAMBDA)
                zA, monA = sidecar_of(fwd, res, stop, shift, truth, index, "A", CURVATURE_LAMBDA)
                zA.update(extra, tau_bot_pre=z2["tau_bot_pre"], sigma_tau_pre=z2["sigma_tau_pre"])
            else:
                zA, monA = dict(z2, config="A", same_as="2pt"), dict(mon2, config="A", same_as="2pt")
            zA.update(hybrid)
            monA.update(hybrid_fire=test["fire"], hybrid_gate=test["gate"], hybrid_rule2=test["rule2"],
                        hybrid_dchi2_max=round(test["dchi2_max"], 3),
                        greedy_tau=np.round(grid * pool.tau_bot, 3).tolist())
            _persist(out_prefix, "A", zA, monA)
        rec.update(two_point=mon2, A=monA, runtime_s=round(time.time() - t0, 1))
        log(f"done: A k={monA['k']} chi2 {monA['chi2']:.2f} pct_w1 {monA['pct_w1']:.3f} "
            f"(two-point {mon2['pct_w1']:.3f}) DOFS {monA['dofs']:.2f}"
            + (" = the two-point retrieval" if "same_as" in monA else ""))
    except Exception as e:                                          # noqa: BLE001  (the record keeps the failure)
        rec.update(skipped=str(e)[:200], traceback=traceback.format_exc())
        print(f"[{index}] {truth.flight}: SKIPPED {rec['skipped']}\n{rec['traceback']}", flush=True)
    Path(f"{out_prefix}.json").write_text(json.dumps(rec))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], forward_of)
