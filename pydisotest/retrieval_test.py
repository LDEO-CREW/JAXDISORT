import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from JAXDISORT import layers, osse_config as oc, retrieval_oe as roe

# ======================================================================================================
# Test Problem retrieval: the retrieval test (opt-in: name this file, or pytest --jaxdisort-tests=all)
# ======================================================================================================
# The worker end to end on 12 VOCALS-REx profiles (the thinnest, the thickest and the most jagged), noise-free, one
# pinned core each, then the analysis and the standard figures. Needs the workspace data that `osse_config` names: the
# truth bundle, the optics table and the truth radiance cache (`scripts/generate_osse_radiances.py`).

PROFILES = (95, 20, 93, 1, 105, 102, 39, 13, 49, 119, 42, 40)
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture(scope="module")
def out_dir(tmp_path_factory):
    if not oc.RADIANCE_CACHE.exists():
        pytest.skip(f"needs the truth radiance cache {oc.RADIANCE_CACHE}")
    out = tmp_path_factory.mktemp("retrieval")
    env = dict(os.environ, PIN_CORES="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
               JAX_COMPILATION_CACHE_DIR=os.path.expanduser("~/.cache/jaxdisort_compilation"))
    run = lambda i: subprocess.run([sys.executable, str(SCRIPTS / "retrieval_worker.py"), str(i), str(out / str(i))],
                                   env=env, capture_output=True, text=True)
    with ThreadPoolExecutor(max(1, os.cpu_count() // 2)) as pool:          # About one worker per physical core
        done = list(pool.map(run, PROFILES))
    for i, proc in zip(PROFILES, done):
        assert proc.returncode == 0, (i, proc.stderr[-2000:])
    return out


def test_worker(out_dir):
    """Every profile is retrieved, and every stage's answer meets the layering tolerance in full."""
    for i in PROFILES:
        rec = json.loads((out_dir / f"{i}.json").read_text())
        assert "skipped" not in rec, (i, rec.get("traceback"))
        for stage in (rec["two_point"], rec["A"]):
            assert stage["converged"] and max(stage["layering_error"], stage["layering_shift"]) <= oc.LAYER_EPS


def test_layering_converged(out_dir):
    """Each answer lies within the layering tolerance of the same retrieval on every layer halved twice: eps posterior
    standard deviations for the layering, and eps / 3 for each of the two tight stops."""
    fwd = oc.build_forward(oc.bands_of(oc.load_optics(oc.OPTICS_CACHE)), "retrieval")
    for i in PROFILES:
        z = np.load(out_dir / f"{i}_A.npz")
        fine = roe.gauss_newton_oe(fwd, z["y"], z["s_grid"], layers.halved(layers.halved(z["s_edges"])), z["x_a_log"],
                                   z["Sa_log"], z["Se"], eps=np.inf, x0=z["x_hat_log"], n_iter=20, lm=1e-2, xtol=None,
                                   cost_rtol=None, ntol=oc.LAYER_EPS / 3)
        d = fine.x - z["x_hat_log"]
        distance = float(np.sqrt(d @ np.linalg.solve(roe.posterior_diagnostics(fine.K, fine.Sa, fine.Se).S_hat, d)))
        assert distance <= oc.LAYER_EPS * (1 + 2 / 3), (i, distance)
        fwd.release_compiled()


def test_analysis_and_figures(out_dir):
    proc = subprocess.run([sys.executable, str(SCRIPTS / "retrieval_analysis.py"), str(out_dir), "--out",
                           str(out_dir / "summary.json")], capture_output=True, text=True)
    assert proc.returncode == 0 and (out_dir / "summary.json").exists(), proc.stderr[-2000:]
    for i in PROFILES:
        proc = subprocess.run([sys.executable, str(SCRIPTS / "plot_retrieved_profile.py"), str(i), "A", str(out_dir)],
                              capture_output=True, text=True)
        assert proc.returncode == 0 and (out_dir / f"{i}_A.png").exists(), (i, proc.stderr[-2000:])
