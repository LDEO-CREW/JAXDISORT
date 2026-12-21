"""The metrics of a set of retrievals, recomputed from the worker's sidecars (`docs/RETRIEVAL.md`, section Posterior
and metrics): the profile-shape error W1 and its baselines, the LWP bias with the width factors, the Mahalanobis
distances with the test of non-adiabaticity, and the DOFS and SIC.

Usage: retrieval_analysis.py <sidecar_dir> [--pattern '*_A.npz'] [--out summary.json]
       retrieval_analysis.py --selftest
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from JAXDISORT import osse_config as oc, retrieval_oe as roe                  # noqa: E402
from JAXDISORT.vocals_io import width_factor_gamma                             # noqa: E402


def lwp_piecewise_adiabatic(r_e, s, tau_bot):
    """LWP [g/m^2] = (2/3) int r_e dtau of the r_e^5-linear profile through ``(s, r_e)``, exactly: on a segment
    int r_e ds = (5/6) ds (r1^6 - r0^6) / (r1^5 - r0^5), and r_e ds where r_e is constant."""
    o = np.argsort(s)
    r, s = np.asarray(r_e, float)[o], np.asarray(s, float)[o]
    r0, r1, ds = r[:-1], r[1:], np.diff(s)
    d5 = r1 ** 5 - r0 ** 5
    flat = np.abs(d5) < 1e-9 * np.maximum(r0 ** 5, 1.0)
    seg = np.where(flat, 0.5 * (r0 + r1) * ds, 5 / 6 * ds * (r1 ** 6 - r0 ** 6) / np.where(flat, 1.0, d5))
    return float(2 / 3 * tau_bot * seg.sum())


def analyze_sidecar(path, re_max):
    """The metrics of one sidecar: a flat dict."""
    d = np.load(path)
    k = int(d["k"])
    s_grid = d["s_grid"]
    tau_bot, tb_t = float(d["tau_bot_ret"]), float(d["truth_tau_bot"])
    re_nodes, r_base = d["re_nodes_ret"], float(d["r_base_ret"])
    S_hat = d["S_hat_log"]

    # LWP and its biases: against the in-situ int LWC dz, and against (2/3) int r_e dtau of the truth, which shares
    # the forward's Q_ext = 2 (the difference of the two is that bookkeeping, not the retrieval's)
    lwp = lwp_piecewise_adiabatic(np.append(re_nodes, r_base), np.append(s_grid, 1.0), tau_bot)
    lwp_z = float(abs(np.trapezoid(d["truth_lwc"], d["truth_altitude"])))
    lwp_tau = float(2 / 3 * np.trapezoid(d["truth_re"], d["truth_tau"]))
    s_dense = d["s_dense"]
    lwp_adia = float(2 / 3 * np.trapezoid(d["re_adia_dense"], s_dense * tb_t))
    # The relative bias with the width factor C(v_e) of a constant v_e, and with each profile's own C = lwp_z / lwp_tau
    rel = lambda v: 100.0 * (v - lwp_z) / lwp_z
    C = dict(C1=1.0, C037=width_factor_gamma(0.037), C046=width_factor_gamma(0.046), Coracle=lwp_z / lwp_tau)

    # Profile shape: W1 of ours, of the best-fit adiabat (the floor of the adiabatic class), of the best constant r_e
    # and of the prior mean, all against the truth on its own tau_bot
    re_truth = d["re_truth_dense"]
    w1 = lambda re, tb: roe.wasserstein_tau(re_truth, s_dense * tb_t, re, s_dense * tb)
    x_a = np.exp(d["x_a_log"])
    w1_ours, w1_adia = w1(d["re_ours_dense"], tau_bot), w1(d["re_adia_dense"], tb_t)

    # Mahalanobis distances in the posterior: of the full state (log), of the r_e block (physical, by the delta
    # method); and of the closest adiabats to the truth and to the estimate. An estimate whose closest adiabat lies
    # outside the 95 % posterior ellipsoid is significantly non-adiabatic.
    s_t = d["truth_tau"] / tb_t
    re_truth_nodes = np.interp(s_grid, s_t, d["truth_re"])
    x_truth = np.log(np.append(re_truth_nodes, [float(d["truth_r_base"]), tb_t]))
    dx = d["x_hat_log"] - x_truth
    S_re = re_nodes[:, None] * S_hat[:k, :k] * re_nodes[None, :]
    Sinv = np.linalg.inv(S_re)
    d2_adia_xhat = roe.best_fit_adiabatic(s_grid, re_nodes, tau_bot, metric="maha", Sinv=Sinv)["d2"]
    return dict(
        index=int(d["index"]), flight=str(d["flight"]), config=str(d["config"]), k=k, tau_bot_ret=tau_bot,
        tau_bot_truth=tb_t, converged=bool(d["converged"]), n_gn=int(d["n_gn"]), chi2_red=float(d["chi2_red"]),
        layering_error=float(d["layering_error"]),
        pct_w1=100.0 * w1_ours / tb_t, w1_adia=w1_adia, d_w1=w1_adia - w1_ours,
        w1_const=w1(np.full_like(re_truth, re_truth.mean()), tb_t),
        w1_prior=w1(np.interp(s_dense, np.append(s_grid, 1.0), x_a[:k + 1] ** 5) ** 0.2, float(x_a[k + 1])),
        lwp_ours=lwp, lwp_truth_z=lwp_z, lwp_truth_tau=lwp_tau, lwp_adia=lwp_adia,
        **{f"lwp_relbias_{c}": rel(v * lwp) for c, v in C.items()},
        **{f"lwp_relbias_adia_{c}": rel(v * lwp_adia) for c, v in C.items()},
        lwp_skill_pct=100.0 * (lwp - lwp_tau) / lwp_z, lwp_artifact_pct=100.0 * (lwp_tau - lwp_z) / lwp_z,
        d2_full=float(dx @ np.linalg.solve(S_hat, dx)),
        d2_re=float((re_nodes - re_truth_nodes) @ Sinv @ (re_nodes - re_truth_nodes)),
        d2_adia_min=roe.best_fit_adiabatic(s_grid, re_truth_nodes, tau_bot, metric="maha", Sinv=Sinv)["d2"],
        d2_adia_xhat=d2_adia_xhat, sig_nonadia=bool(d2_adia_xhat > stats.chi2.ppf(0.95, k)),
        dofs=float(d["dofs"]), sic=float(d["sic"]), dofs_profile=float(d["dofs_profile"]),
        dofs_r_base=float(d["dofs_r_base"]), dofs_tau_bot=float(d["dofs_tau_bot"]),
        re_max_edge=bool(re_nodes[0] >= re_max - 1.0))           # The top node within 1 um of the table's ceiling


def summarize(rows):
    """Population statistics per configuration, and the flags."""
    st = lambda v: (dict(n=len(v), mean=float(np.mean(v)), median=float(np.median(v)),
                         p10=float(np.percentile(v, 10)), p90=float(np.percentile(v, 90)), min=float(np.min(v)),
                         max=float(np.max(v))) if len(v) else dict(n=0))
    out = dict(n=len(rows), by_config={})
    for cfg in sorted({r["config"] for r in rows}):
        R = [r for r in rows if r["config"] == cfg]
        col = lambda key: np.array([r[key] for r in R], float)
        out["by_config"][cfg] = dict(
            n=len(R), converged_frac=float(col("converged").mean()), d_w1_win_rate=float((col("d_w1") > 0).mean()),
            sig_nonadia_frac=float(col("sig_nonadia").mean()),
            **{key: st(col(key)) for key in ("pct_w1", "w1_adia", "d_w1", "w1_const", "w1_prior", "d2_re",
                                             "d2_adia_min", "d2_adia_xhat", "dofs", "sic", "layering_error")},
            # The LWP bias as BP2026 report it: the signed mean and the mean absolute relative difference
            **{f"lwp_avg_abs_pct_{c}": float(np.mean(np.abs(col(f"lwp_relbias_{c}"))))
               for c in ("C1", "C037", "C046", "Coracle")},
            **{f"lwp_adia_avg_abs_pct_{c}": float(np.mean(np.abs(col(f"lwp_relbias_adia_{c}"))))
               for c in ("C1", "C037", "C046", "Coracle")},
            lwp_signed_pct_C1=float(col("lwp_relbias_C1").mean()),
            lwp_skill_signed_pct=float(col("lwp_skill_pct").mean()),
            lwp_skill_avg_abs_pct=float(np.abs(col("lwp_skill_pct")).mean()),
            lwp_artifact_pct_mean=float(col("lwp_artifact_pct").mean()))
    out["flags"] = dict(non_converged=[(r["index"], r["config"]) for r in rows if not r["converged"]],
                        re_max_edge=[(r["index"], r["config"]) for r in rows if r["re_max_edge"]])
    return out


def run(sidecar_dir, pattern, out_json):
    paths = sorted(Path(sidecar_dir).glob(pattern))
    if not paths:
        raise SystemExit(f"no {pattern} under {sidecar_dir}")
    rows = [analyze_sidecar(p, oc.RE_BOUNDS[1]) for p in paths]
    print(f"{'idx':>4} {'flight':>6} {'cfg':>3} {'k':>2} {'tau_bot':>7} {'conv':>4} {'pct_w1':>7} {'d_w1':>7} "
          f"{'LWP%':>6} {'d2_re':>7} {'d2a_x':>7} {'sig':>3} {'DOFS':>5}")
    for r in sorted(rows, key=lambda r: (r["index"], r["config"])):
        print(f"{r['index']:>4} {r['flight']:>6} {r['config']:>3} {r['k']:>2} {r['tau_bot_truth']:>7.2f} "
              f"{str(r['converged'])[0]:>4} {r['pct_w1']:>7.3f} {r['d_w1']:>+7.3f} {r['lwp_relbias_C1']:>+6.1f} "
              f"{r['d2_re']:>7.2f} {r['d2_adia_xhat']:>7.2f} {'Y' if r['sig_nonadia'] else '.':>3} {r['dofs']:>5.2f}")
    summary = summarize(rows)
    print(json.dumps(summary, indent=1))
    if out_json:
        Path(out_json).write_text(json.dumps(dict(rows=rows, summary=summary), indent=1))
    return rows, summary


def selftest():
    """The LWP formula against its limits and a dense integral, and every metric on a synthetic sidecar."""
    import tempfile
    assert abs(lwp_piecewise_adiabatic([10.0, 1e-3], [0.0, 1.0], 20.0) - 5 / 9 * 20 * 10) < 1e-2   # (5/9) tau r_top
    assert abs(lwp_piecewise_adiabatic([8.0, 8.0], [0.0, 1.0], 15.0) - 2 / 3 * 8 * 15) < 1e-9
    s = np.linspace(0.0, 1.0, 4001)
    re = (6.0 ** 5 + (11.0 ** 5 - 6.0 ** 5) * (1 - s)) ** 0.2
    assert abs(lwp_piecewise_adiabatic([11.0, 6.0], [0.0, 1.0], 12.0) - 2 / 3 * np.trapezoid(re, 12 * s)) < 1e-6
    k, tb = 4, 12.0
    s_grid, re_nodes, r_base = np.linspace(0.0, 0.75, k), np.array([11.0, 10.0, 8.5, 7.0]), 6.0
    s_dense = np.linspace(0, 1, 50)
    re_dense = np.interp(s_dense, np.append(s_grid, 1.0), np.append(re_nodes, r_base) ** 5) ** 0.2
    truth_tau = np.linspace(0, tb, 61)                    # The nodes are samples
    truth_re = np.interp(truth_tau / tb, np.append(s_grid, 1.0), np.append(re_nodes, r_base) ** 5) ** 0.2 + 0.3
    x = np.log(np.r_[re_nodes, r_base, tb])
    sc = dict(index=13, flight="RF13", config="A", k=k, s_grid=s_grid, tau_bot_ret=tb, truth_tau_bot=tb,
              r_base_ret=r_base, re_nodes_ret=re_nodes, x_hat_log=x, x_a_log=x + 0.1,
              S_hat_log=np.diag(np.r_[np.full(k, 0.01), 0.04, 1e-4]), s_dense=s_dense, re_ours_dense=re_dense,
              re_truth_dense=np.interp(s_dense, truth_tau / tb, truth_re), re_adia_dense=re_dense,
              truth_tau=truth_tau, truth_re=truth_re, truth_lwc=np.linspace(0.35, 0.0, 61),
              truth_altitude=np.linspace(1200, 900, 61), truth_r_base=r_base + 0.3, converged=True, n_gn=6,
              chi2_red=0.9, layering_error=0.05, dofs=2.7, sic=9.0, dofs_profile=1.6, dofs_r_base=0.1,
              dofs_tau_bot=1.0)
    with tempfile.TemporaryDirectory() as td:
        np.savez(Path(td) / "13_A.npz", **sc)
        rows, summary = run(td, "*_A.npz", None)
    row = rows[0]
    assert abs(row["lwp_ours"] - 2 / 3 * np.trapezoid(re_dense, tb * s_dense)) < 0.02 * row["lwp_ours"]
    assert row["d_w1"] == 0.0 and not row["re_max_edge"] and np.isfinite(row["d2_adia_min"])
    # The truth is 0.3 um above the estimate at every node: d2_re = sum (0.3 / (0.1 r_e))^2
    assert abs(row["d2_re"] / np.sum((0.3 / (0.1 * re_nodes)) ** 2) - 1) < 1e-9
    print("selftest passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sidecar_dir", nargs="?")
    ap.add_argument("--pattern", default="*_A.npz")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        run(a.sidecar_dir, a.pattern, a.out)
