"""The truth radiances of the observing-system simulation: discrete ordinates through each VOCALS-REx in-situ profile,
every sample a knot, at the 40 views, with a converged layering and stream count (`docs/RETRIEVAL.md`, section OSSE
discipline). Three parts, which `consolidate` adds:

- From the depth-resolution layering (`layers.depth_resolution_edges`) with `START` layers, doubled while fewer than
  the knot intervals, every layer is halved until the layering error estimate of the coarser of the last two
  layerings is at most ``osse_config.TRUTH_TOL``, with the retrieval's streams and modes, uncorrected; the finer
  reflectances are kept.
- The stream correction, at the start layering: the reflectances with ``osse_config.TRUTH_NQUAD`` streams and
  ``TRUTH_NFOURIER`` modes less those with the retrieval's.
- Its resolved part, where ``TRUTH_NQUAD`` streams still truncate the phase function: per band, N_b, the smallest of
  256, 512 and 1024 streams whose truncation fraction stays at most ``TRUTH_F_MAX`` over the profile's r_e, and the
  reflectances with N_b streams less those with ``TRUTH_NQUAD`` (``TRUTH_NFOURIER`` modes), on `RESOLVED_LAYERS`
  layers in equal steps of depth resolution (the knots ignored) with `RESOLVED_GAUSS` points each, which moves it by
  at most 0.0003 noise units against 32 layers.

Usage: generate_osse_radiances.py <index> <out_dir>                 one profile: <out_dir>/osse_<index>.npz/.json
       generate_osse_radiances.py streams <index> <out_dir>         its stream correction: <out_dir>/streams_<index>.npz
       generate_osse_radiances.py resolved <index> <out_dir>        its resolved part: <out_dir>/resolved_<index>.npz
       generate_osse_radiances.py consolidate <out_dir> <out.npz>   the cache that osse_config.load_radiance reads
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from JAXDISORT import runtime_setup                                       # noqa: E402
runtime_setup.setup()                                                      # Before JAX is imported
from JAXDISORT import layers, osse_config as oc, vocals_io as vio         # noqa: E402
from JAXDISORT.retrieval_oe import RetrievalForward                       # noqa: E402

TAU_BOT_OK = (0.3, 100.0)                      # Profiles outside are segmentation artifacts
FIELDS = ("y", "tau", "re", "r_base", "tau_bot", "lwc", "altitude", "flight")
START = 32                                     # Layers of the start layering
RESOLVED_STREAMS, RESOLVED_LAYERS, RESOLVED_GAUSS = (256, 512, 1024), 4, 16


def _truth_state(truth):
    """The state of a profile, every sample a knot (``s_nodes``, ``x``), and its start layering's edges."""
    interior = truth.tau < truth.tau_bot - 1e-9
    s_nodes = truth.tau[interior] / truth.tau_bot
    n = START
    while n < s_nodes.size:
        n *= 2
    return (s_nodes, np.log(np.append(truth.r_e[interior], [truth.r_base, truth.tau_bot])),
            layers.depth_resolution_edges(np.append(s_nodes, 1.0), truth.tau_bot, n))


def generate_one(index, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    truth = vio.load_all_profiles(oc.VOCALS_DATA)[index]
    _, sig = oc.signature()
    rec = dict(index=index, flight=truth.flight, signature_hash=sig)
    t0 = time.time()
    if TAU_BOT_OK[0] <= truth.tau_bot <= TAU_BOT_OK[1] and truth.tau.size >= 5:
        fwd = oc.build_forward(oc.load_optics(oc.OPTICS_CACHE), "full", band_batch=1, correction=None)
        s_nodes, x, edges = _truth_state(truth)
        y = np.asarray(fwd.forward(x, s_nodes, edges), float)
        errors = []
        while not errors or errors[-1] > oc.TRUTH_TOL:
            fwd.release_compiled()                     # Every layering compiles anew
            edges = layers.halved(edges)
            y_fine = np.asarray(fwd.forward(x, s_nodes, edges), float)
            errors.append(layers.layering_error(y, y_fine, oc.noise().Se(y_fine, n_bands=oc.NB)))
            y = y_fine
            print(f"[{index}] {edges.size - 1} layers: the error of the previous layering is {errors[-1]:.3g}",
                  flush=True)
        np.savez(out_dir / f"osse_{index}.npz", index=index, flight=truth.flight, signature_hash=sig,
                 truth_tol=oc.TRUTH_TOL, y=y, n_layers=edges.size - 1, layering_errors=errors, tau=truth.tau,
                 re=truth.r_e, r_base=truth.r_base, tau_bot=truth.tau_bot, lwc=truth.lwc, altitude=truth.altitude)
        rec.update(n_layers=edges.size - 1, layering_errors=errors, runtime_s=round(time.time() - t0, 1))
    else:
        rec["skipped"] = f"degenerate profile (tau_bot {truth.tau_bot:.2f}, {truth.tau.size} samples)"
    print(f"[{index}] {json.dumps(rec)}", flush=True)
    (out_dir / f"osse_{index}.json").write_text(json.dumps(rec))


def stream_correction(index, out_dir):
    """The stream correction of profile ``index`` (a GPU's memory holds it up to the 128 layers of the start
    layerings): <out_dir>/streams_<index>.npz, nothing for a degenerate profile."""
    truth = vio.load_all_profiles(oc.VOCALS_DATA)[index]
    if not (TAU_BOT_OK[0] <= truth.tau_bot <= TAU_BOT_OK[1] and truth.tau.size >= 5):
        return
    table = oc.load_optics(oc.OPTICS_CACHE)
    s_nodes, x, edges = _truth_state(truth)
    y = {}
    for NQuad, NFourier in ((oc.TRUTH_NQUAD, oc.TRUTH_NFOURIER), (oc.NQUAD, oc.NFOURIER)):
        fwd = oc.build_forward(table, "full", band_batch=1, NQuad=NQuad, NFourier=NFourier, correction=None)
        y[NQuad] = np.asarray(fwd.forward(x, s_nodes, edges), float)
        fwd.release_compiled()
    np.savez(Path(out_dir) / f"streams_{index}.npz", index=index, signature_hash=oc.signature()[1],
             correction=y[oc.TRUTH_NQUAD] - y[oc.NQUAD])
    print(f"[{index}] stream correction at {edges.size - 1} layers", flush=True)


def resolved_correction(index, out_dir):
    """The resolved part of the stream correction of profile ``index``: <out_dir>/resolved_<index>.npz, nothing for a
    degenerate profile. On one CPU core a profile takes 1 to 6 minutes and up to 23 GB (1024 streams)."""
    truth = vio.load_all_profiles(oc.VOCALS_DATA)[index]
    if not (TAU_BOT_OK[0] <= truth.tau_bot <= TAU_BOT_OK[1] and truth.tau.size >= 5):
        return
    table = oc.load_optics(oc.OPTICS_CACHE)
    s_nodes, x, _ = _truth_state(truth)
    edges = layers.depth_resolution_edges(np.array([0.0, 1.0]), truth.tau_bot, RESOLVED_LAYERS)
    # The table rows bracketing the profile's r_e, between which the forward interpolates
    r_e, leg = np.exp(x[:-1]), np.asarray(table["leg"])
    lo, hi = np.clip([int(np.floor((r_e.min() - table["re_min"]) / table["dr"])),
                      int(np.ceil((r_e.max() - table["re_min"]) / table["dr"]))], 0, leg.shape[1] - 1)
    n_b = [next((N for N in RESOLVED_STREAMS if np.abs(leg[b, lo:hi + 1, N]).max() <= oc.TRUTH_F_MAX),
                RESOLVED_STREAMS[-1]) for b in range(leg.shape[0])]
    correction = np.zeros((leg.shape[0], oc.N_VIEW_FULL))
    for b, N in enumerate(n_b):
        if N > oc.TRUTH_NQUAD:
            band = dict(table, omega=np.asarray(table["omega"])[b:b + 1], leg=leg[b:b + 1])
            y = []
            for NQuad in (N, oc.TRUTH_NQUAD):
                fwd = RetrievalForward(band, NQuad=NQuad, NFourier=oc.TRUTH_NFOURIER, mu0=oc.MU0, I0=oc.I0,
                                       phi0=oc.PHI0, view_mu=oc.VIEW_MU_FULL, view_phi=oc.VIEW_PHI_FULL,
                                       albedo=oc.ALBEDO, re_bounds=oc.RE_BOUNDS, tau_bounds=oc.TAU_BOUNDS,
                                       n_gauss=RESOLVED_GAUSS, band_batch=1, correction=None)
                y.append(np.asarray(fwd.forward(x, s_nodes, edges), float))
                fwd.release_compiled()
            correction[b] = y[0] - y[1]
    np.savez(Path(out_dir) / f"resolved_{index}.npz", index=index, signature_hash=oc.signature()[1],
             correction=correction.reshape(-1), n_b=np.array(n_b))
    print(f"[{index}] resolved streams per band {n_b}", flush=True)


def consolidate(out_dir, out_npz):
    """Merges the profiles of ``out_dir`` with their stream corrections and the corrections' resolved parts, which must
    share this observing system and one truth tolerance."""
    _, want = oc.signature()
    merged, tols = dict(signature_hash=want), set()
    for f in sorted(Path(out_dir).glob("osse_*.npz")):
        d, c, r = (np.load(f.with_name(f.name.replace("osse_", part))) for part in ("osse_", "streams_", "resolved_"))
        if not str(d["signature_hash"]) == str(c["signature_hash"]) == str(r["signature_hash"]) == want:
            raise ValueError(f"{f.name} was made under another observing system; regenerate it")
        tols.add(float(d["truth_tol"]))
        merged.update({f"{int(d['index'])}_{k}": d[k] for k in FIELDS})
        merged[f"{int(d['index'])}_y"] = d["y"] + c["correction"] + r["correction"]
    if len(tols) != 1:
        raise ValueError(f"one truth tolerance per cache, not {sorted(tols)}")
    merged["truth_tol"] = tols.pop()
    np.savez(out_npz, **merged)
    print(f"{len(merged) // len(FIELDS)} profiles -> {out_npz} (signature {want}, truth_tol {merged['truth_tol']})")


if __name__ == "__main__":
    if sys.argv[1] == "consolidate":
        consolidate(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "streams":
        stream_correction(int(sys.argv[2]), sys.argv[3])
    elif sys.argv[1] == "resolved":
        resolved_correction(int(sys.argv[2]), sys.argv[3])
    else:
        generate_one(int(sys.argv[1]), sys.argv[2])
