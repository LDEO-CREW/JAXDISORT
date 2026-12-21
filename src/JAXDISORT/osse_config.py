"""The observing system of the VOCALS-REx observing-system simulation, shared by the truth generator and the
retrieval (`docs/RETRIEVAL.md`, sections Observing system and OSSE discipline).

The truth radiances y = F(truth) are computed once (`scripts/generate_osse_radiances.py`) and every retrieval loads
them. That is safe only if both assume the same observing system: `signature` fingerprints it, and `load_radiance`
refuses a cache made under another. How accurately y was computed (its layering tolerance) is not part of what y
means; it is carried as an accuracy tag instead.
"""
from math import pi
from pathlib import Path
import hashlib
import json
import os

import numpy as np

# --- the observing system ----------------------------------------------------------------------------------------------
# Bands (um); OSSE_BANDS (comma-separated) overrides them, and they are in the signature.
BANDS = ([float(b) for b in os.environ["OSSE_BANDS"].split(",")] if os.environ.get("OSSE_BANDS")
         else [0.55, 0.67, 0.86, 1.038, 1.24, 1.64, 2.13, 2.26, 3.7])
NB = len(BANDS)
NQUAD = 64
NFOURIER = 32                          # Fourier modes of every band (`docs/RETRIEVAL.md`, section Forward)
TRUTH_NQUAD, TRUTH_NFOURIER = 256, 96  # of the truth radiances' stream correction (section OSSE discipline)
TRUTH_F_MAX = 1e-6                     # ... and of its resolved part: the delta-M truncation fraction left
NLEG_ALL = 1536                        # phase function moments; those beyond NQUAD enter the TMS correction only
N_GL = 4096                            # Gauss-Legendre nodes projecting the Mie phase function (>= 2.35 NLEG_ALL)
N_PHYS = NQUAD // 2                    # the 32 retrieval views, as many as the streams resolve
N_VIEW_FULL = N_PHYS + 8               # the 40 views of the truth radiances: the retrieval's and 8 in their gaps
GLORY_DEG = 5.0                        # no view lies within this many degrees of backscatter (the glory)
MU_HI, MU_LO = 0.95, 0.25              # view zenith angles from about 18 to 76 degrees
MU0 = 0.9
I0 = 1.0
PHI0 = 0.0
ALBEDO = 0.06                          # Lambertian sea surface
# Effective variance of the size distribution of the optics (OSSE_VEFF overrides; in the signature)
V_EFF = float(os.environ.get("OSSE_VEFF", "0.029"))
# The assumed error model, a noise_model.from_spec string (OSSE_NOISE overrides). The truth radiances are noise-free,
# so it is not in the signature.
NOISE_SPEC = os.environ.get("OSSE_NOISE", "band")
RE_BOUNDS = (2.0, float(os.environ.get("OSSE_RE_MAX", "22.0")))    # optics table support and state bounds (um)
TAU_BOUNDS = (0.1, 60.0)                                           # state bounds of tau_bot
RE_GRID_N = 181                        # effective radii of the optics table
N_RADII = 4096                         # radii of its size-distribution quadrature

# --- the layering of the forward model (`docs/RETRIEVAL.md`, section Forward) ------------------------------------------
LAYER_EPS = 0.1             # layering error allowed in a retrieval, in posterior standard deviations
START_LAYERS = 16           # the layer count choose_layering starts from
LAYER_CORRECTION = (16, 2)  # RetrievalForward's layering correction: 16 streams, layers halved twice
N_GAUSS = 2                 # points per layer at which its optics are averaged
TRUTH_TOL = 0.01            # layering error of the truth radiances, in noise units

# --- data locations: the workspace (the folder holding this repository) ------------------------------------------------
_WORKSPACE = Path(__file__).resolve().parents[3]
OPTICS_CACHE = Path(os.environ.get("OPTICS_CACHE", _WORKSPACE / "data" / f"optics_table_{NB}band_ve{V_EFF:g}.npz"))
RADIANCE_CACHE = Path(os.environ.get("RADIANCE_CACHE",
                                     _WORKSPACE / "data" / f"osse_radiances_do_{NB}band_ve{V_EFF:g}.npz"))
# A truth bundle (vocals_io.save_profiles) or the directory of the flight netCDFs
VOCALS_DATA = Path(os.environ.get("VOCALS_DATA", _WORKSPACE / "data" / "vocals_truths_from_sidecars.npz"))


def _irregular_views(n_total, n_retr, mu_hi, mu_lo, mu0, glory_deg):
    """View zenith angles from arccos(mu_hi) to arccos(mu_lo), both ends included, the interior a golden-ratio
    (low-discrepancy) sequence, nested so that the first ``n_retr`` generated are the retrieval's: their cosines, sorted
    from near-nadir to oblique, and the indices of the retrieval's among them. Irregular, as multi-angle instruments
    are (`docs/RETRIEVAL.md`, section Observing system)."""
    th_hi, th_lo, th0 = np.degrees(np.arccos(mu_hi)), np.degrees(np.arccos(mu_lo)), np.degrees(np.arccos(mu0))
    order, i = [0.0, 1.0], 1
    while len(order) < n_total:
        t = (i * 0.6180339887498949) % 1.0
        if all(abs(t - o) > 0.012 for o in order) and abs(th_hi + t * (th_lo - th_hi) - th0) >= glory_deg:
            order.append(t)
        i += 1
    th_full = th_hi + np.sort(order) * (th_lo - th_hi)
    th_retr = th_hi + np.sort(order[:n_retr]) * (th_lo - th_hi)
    return np.cos(np.radians(th_full)), np.array(sorted(int(np.argmin(np.abs(th_full - t))) for t in th_retr))


VIEW_MU_FULL, RETRIEVAL_VIEW_IDX = _irregular_views(N_VIEW_FULL, N_PHYS, MU_HI, MU_LO, MU0, GLORY_DEG)
VIEW_PHI_FULL = np.full(N_VIEW_FULL, pi)       # the principal plane, backscatter side: |theta - theta0| from backscatter
VIEW_MU = VIEW_MU_FULL[RETRIEVAL_VIEW_IDX]
VIEW_PHI = VIEW_PHI_FULL[RETRIEVAL_VIEW_IDX]


def signature():
    """Fingerprint of everything that defines what the truth radiances mean: ``(payload, hash)``."""
    payload = dict(
        solver="do", bands=[float(b) for b in BANDS], nquad=NQUAD, nfourier=NFOURIER, truth_nquad=TRUTH_NQUAD,
        truth_nfourier=TRUTH_NFOURIER, truth_f_max=TRUTH_F_MAX, mu0=MU0, i0=I0, phi0=PHI0,
        nleg_all=NLEG_ALL, n_gl=N_GL, v_eff=V_EFF, albedo=ALBEDO, re_bounds=list(RE_BOUNDS), re_grid_n=RE_GRID_N,
        n_radii=N_RADII, view_mu_full=[round(float(m), 6) for m in VIEW_MU_FULL],
        retrieval_view_idx=[int(i) for i in RETRIEVAL_VIEW_IDX], view_phi=round(float(VIEW_PHI_FULL[0]), 6),
        delta_M=True, NT_cor=True, x64=True,
    )
    return payload, hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def bands_of(table):
    """The rows of an optics table for `BANDS`, in their order."""
    wl = np.asarray(table["wavelengths"], float)
    idx = [int(np.argmin(np.abs(wl - b))) for b in BANDS]
    if not np.allclose(wl[idx], BANDS):
        raise ValueError(f"optics table bands {wl} do not contain {BANDS}")
    return dict(table, wavelengths=wl[idx], omega=np.asarray(table["omega"])[idx], leg=np.asarray(table["leg"])[idx])


def load_optics(cache_path):
    """The optics table of this observing system, from ``cache_path`` or built there (the Mie computation takes long)."""
    from JAXDISORT import optics_table as ot
    return ot.build_or_load_table(BANDS, RE_BOUNDS[0], RE_BOUNDS[1], RE_GRID_N, V_EFF, cache_path=cache_path,
                                  n_radii=N_RADII, NLeg=NLEG_ALL, n_gl=N_GL)


def build_forward(table, views, band_batch=None, NQuad=NQUAD, NFourier=NFOURIER, correction=LAYER_CORRECTION):
    """The retrieval's forward model (`retrieval_oe.RetrievalForward`) on ``table``'s bands. ``views``: ``"retrieval"``
    or ``"full"`` (the 40 of the truth radiances). ``band_batch``, the number of bands computed at once,
    defaults to 1 on CPUs (the memory of one band) and to all on GPUs; ``NQuad`` and ``NFourier``, to the retrieval's;
    ``correction``, the layering correction (`RetrievalForward`), to the retrieval's."""
    import jax
    from JAXDISORT.retrieval_oe import RetrievalForward
    vm, vp = (VIEW_MU_FULL, VIEW_PHI_FULL) if views == "full" else (VIEW_MU, VIEW_PHI)
    if band_batch is None:
        band_batch = 1 if jax.default_backend() == "cpu" else NB
    return RetrievalForward(table, NQuad=NQuad, NFourier=NFourier, mu0=MU0, I0=I0, phi0=PHI0, view_mu=vm, view_phi=vp,
                            albedo=ALBEDO, re_bounds=RE_BOUNDS, tau_bounds=TAU_BOUNDS, n_gauss=N_GAUSS,
                            band_batch=band_batch, correction=correction)


def noise():
    """The assumed error model (`NOISE_SPEC`)."""
    from JAXDISORT import noise_model
    return noise_model.from_spec(NOISE_SPEC)


def select_retrieval_views(y_full):
    """The retrieval views of a band-major measurement at the 32 views: shape NB * len(RETRIEVAL_VIEW_IDX)."""
    return np.asarray(y_full, float).reshape(NB, N_VIEW_FULL)[:, RETRIEVAL_VIEW_IDX].reshape(-1)


def load_radiance(cache_path, index):
    """The truth radiances of profile ``index`` and its truth fields, from a cache whose signature must be this
    observing system's; ``truth_tol`` is the cache's layering tolerance."""
    d = np.load(cache_path)
    _, want = signature()
    if str(d["signature_hash"]) != want:
        raise ValueError(f"radiance cache {cache_path} was made under another observing system "
                         f"({d['signature_hash']} != {want}); regenerate it with generate_osse_radiances.py")
    rec = {k: d[f"{int(index)}_{k}"] for k in ("y", "tau", "re", "r_base", "tau_bot", "lwc", "altitude", "flight")}
    rec["truth_tol"] = float(d["truth_tol"])
    return rec
