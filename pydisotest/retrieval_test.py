import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jax
import numpy as np
import pytest

from JAXDISORT import layers, osse_config as oc, retrieval_oe as roe

# ======================================================================================================
# Test Problem retrieval: the retrieval test (opt-in: name this file, or pytest --jaxdisort-tests=all)
# ======================================================================================================
# A campaign (`scripts/retrieval_campaign.py`) of 12 VOCALS-REx profiles (the thinnest, the thickest and the most
# jagged), noise-free, then the analysis and the standard figures. Needs the workspace data that `osse_config` names: the
# truth bundle, the optics table and the truth radiance cache (`scripts/generate_osse_radiances.py`).

PROFILES = (95, 20, 93, 1, 105, 102, 39, 13, 49, 119, 42, 40)
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture(scope="module")
def out_dir(tmp_path_factory):
    if not oc.RADIANCE_CACHE.exists():
        pytest.skip(f"needs the truth radiance cache {oc.RADIANCE_CACHE}")
    out = tmp_path_factory.mktemp("retrieval")
    proc = subprocess.run([sys.executable, str(SCRIPTS / "retrieval_campaign.py"), str(out), *map(str, PROFILES)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return out


def test_campaign(out_dir):
    """Every profile is retrieved, and every stage's answer meets the layering tolerance in full."""
    for i in PROFILES:
        rec = json.loads((out_dir / f"{i}.json").read_text())
        assert "skipped" not in rec, (i, rec.get("traceback"))
        for stage in (rec["two_point"], rec["A"]):
            assert stage["converged"] and max(stage["layering_error"], stage["layering_shift"]) <= oc.LAYER_EPS


def test_layering_converged(out_dir):
    """Each answer lies within the layering tolerance of the same retrieval on every layer halved twice (`resolve`)."""
    # A process of its own: this one computes on the CPU (`conftest.py`) and has started NumPy's many BLAS threads
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", JAX_COMPILATION_CACHE_DIR=jax.config.jax_compilation_cache_dir)
    proc = subprocess.run([sys.executable, __file__, str(out_dir)], capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stderr[-2000:]


def test_analysis_and_figures(out_dir):
    proc = subprocess.run([sys.executable, str(SCRIPTS / "retrieval_analysis.py"), str(out_dir), "--out",
                           str(out_dir / "summary.json")], capture_output=True, text=True)
    assert proc.returncode == 0 and (out_dir / "summary.json").exists(), proc.stderr[-2000:]
    for i in PROFILES:
        proc = subprocess.run([sys.executable, str(SCRIPTS / "plot_retrieved_profile.py"), str(i), "A", str(out_dir)],
                              capture_output=True, text=True)
        assert proc.returncode == 0 and (out_dir / f"{i}_A.png").exists(), (i, proc.stderr[-2000:])


def resolve(out_dir):
    """Re-solves every answer from itself on every layer halved twice, batched as in a campaign (on the GPU if there is
    one): it moves by at most eps posterior standard deviations for the layering, and eps / 3 for each of the two tight
    stops."""
    sys.path.insert(0, str(SCRIPTS))
    import retrieval_campaign as rc
    fwd = rc.BatchedForward(rc.rw.forward_of(rc.rw.OPTICS))

    def check(i):
        z = np.load(out_dir / f"{i}_A.npz")
        fine = roe.gauss_newton_oe(fwd, z["y"], z["s_grid"], layers.halved(layers.halved(z["s_edges"])), z["x_a_log"],
                                   z["Sa_log"], oc.noise_covariance(z["y"]), eps=np.inf, x0=z["x_hat_log"],
                                   **rc.rw.TIGHT)
        d = fine.x - z["x_hat_log"]
        distance = float(np.sqrt(d @ np.linalg.solve(roe.posterior_diagnostics(fine.K, fine.Sa, fine.Se).S_hat, d)))
        assert distance <= oc.LAYER_EPS * (1 + 2 / 3), (i, distance)

    with ThreadPoolExecutor(len(PROFILES)) as profiles:
        list(profiles.map(check, PROFILES))


if __name__ == "__main__":
    resolve(Path(sys.argv[1]))
