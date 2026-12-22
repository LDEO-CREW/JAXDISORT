"""A retrieval campaign: many VOCALS-REx profiles in one run (`docs/RETRIEVAL.md`, section Campaigns).

Usage: retrieval_campaign.py <out_dir> [<index> ...]        (default: every usable profile)

Writes what `retrieval_worker.py` writes, ``<out_dir>/<index>...``, by the same code: each profile's retrieval runs in a
thread, and `BatchedForward` evaluates the threads' reflectances and Jacobians together, on the GPU if there is one.

Env: those of `retrieval_worker.py`.
"""
import collections
import json
import os
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")                                      # Read by NumPy and JAX
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", os.path.expanduser("~/.cache/jaxdisort_compilation"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import retrieval_worker as rw                                                           # noqa: E402
from retrieval_worker import oc, roe, vio                                               # noqa: E402

import jax                                                                              # noqa: E402
import numpy as np                                                                      # noqa: E402

KNOTS = 24                     # knots of every profile, padded below the base; a candidate pool has up to 21
COLUMNS = 3                    # Jacobian columns of a unit: those of the two-point state
# The layers of one call's units together (at least one unit), to which its memory and time are proportional: 7 GB for a
# GPU's 576; and the threads that make the calls
CALL_LAYERS, CALLERS = (576, 2) if jax.default_backend() == "gpu" else (1, len(os.sched_getaffinity(0)))


class BatchedForward(roe.RetrievalForward):
    """The forward model ``fwd`` for many threads at once. A unit of work is one band of one profile: its reflectances,
    or `COLUMNS` columns of its Jacobian. Units of one layer count are evaluated in one call, padded to its fixed size,
    whichever profiles, bands and grids they come from."""

    def __init__(self, fwd):
        vars(self).update(vars(fwd))
        self._waiting, self._arrival = collections.defaultdict(list), threading.Condition()
        self._compiled, self._compiling = {}, collections.defaultdict(threading.Lock)

        def reflectances(band, s_knots, q, s_edges, omega, leg):
            return self._reflectance(s_knots, q[:-1], q[-1], s_edges, omega[band][None], leg[band][None])

        def columns(band, s_knots, q, s_edges, cols, omega, leg):
            f = lambda q: reflectances(band, s_knots, q, s_edges, omega, leg)
            return jax.vmap(lambda e: jax.jvp(f, (q,), (e,))[1], out_axes=1)(
                jax.nn.one_hot(cols, KNOTS + 1, dtype=float))

        self._kernels = dict(reflectances=jax.jit(jax.vmap(reflectances, (0, 0, 0, 0, None, None))),
                             columns=jax.jit(jax.vmap(columns, (0, 0, 0, 0, 0, None, None))))
        for _ in range(CALLERS):
            threading.Thread(target=self._call, daemon=True).start()

    def _call(self):
        """Evaluates the waiting units, the shape with the most of them first."""
        while True:
            with self._arrival:
                self._arrival.wait_for(lambda: self._waiting)
                shape = max(self._waiting, key=lambda s: len(self._waiting[s]))
                units, n = self._waiting.pop(shape), max(1, CALL_LAYERS // shape[1])
                if len(units) > n:
                    self._waiting[shape] = units[n:]
                    units = units[:n]
            futures, inputs = zip(*units)
            try:
                args = [np.stack(a + (a[-1],) * (n - len(units))) for a in zip(*inputs)] + [self._omega, self._leg]
                with self._compiling[shape]:
                    if shape not in self._compiled:
                        self._compiled[shape] = self._kernels[shape[0]].lower(*args).compile()
                for future, y in zip(futures, np.asarray(self._compiled[shape](*args))):
                    future.set_result(y)
            except Exception as e:                                  # noqa: BLE001  (raised in the profiles' threads)
                for future in futures:
                    future.set_exception(e)

    def _evaluate(self, kernel, re_vals, s_knots, tau_bot, s_edges, rest):
        """``kernel`` for every band and, within it, each of ``rest``, its remaining arguments: stacked."""
        n = KNOTS - len(s_knots)
        s_knots, q = np.append(s_knots, 2.0 + np.arange(n)), np.r_[re_vals, np.full(n, re_vals[-1]), tau_bot]
        units = [(Future(), (band, s_knots, q, s_edges, *r)) for band in range(self.n_bands) for r in rest]
        with self._arrival:
            self._waiting[kernel, len(s_edges) - 1] += units
            self._arrival.notify_all()
        return np.stack([future.result() for future, _ in units])

    def forward(self, x, s_nodes, s_edges):
        q = np.exp(x)
        return self._evaluate("reflectances", q[:-1], np.append(s_nodes, 1.0), q[-1], s_edges, [()]).reshape(-1)

    def jacobian(self, x, s_nodes, s_edges):
        q = np.exp(x)
        return self.pool_jacobian(q[:-1], np.append(s_nodes, 1.0), q[-1], s_edges) * q

    def pool_jacobian(self, re_vals, s_pool, tau_bot, s_edges):
        cols = np.append(np.arange(len(s_pool)), KNOTS)                         # Of the padded q
        rows = np.append(cols, np.full(-cols.size % COLUMNS, -1)).reshape(-1, COLUMNS)          # -1: a zero tangent
        K = self._evaluate("columns", re_vals, s_pool, tau_bot, s_edges, list(zip(rows)))
        K = K.reshape(self.n_bands, len(rows), self.n_view, COLUMNS).swapaxes(1, 2)
        return K.reshape(self.m, -1)[:, :cols.size]

    def release_compiled(self):
        """The compiled functions are few, and every profile shares them."""


def main(out_dir, indices):
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    fwds = {path: BatchedForward(rw.forward_of(path)) for path in (rw.OPTICS, rw.VE_ERROR_TABLE) if path}
    with ThreadPoolExecutor(len(indices)) as profiles:
        list(profiles.map(lambda i: rw.main(i, str(out_dir / str(i)), fwds.__getitem__), indices))
    print(f"{len(indices)} profiles: {(time.time() - t0) / 60:.1f} min", flush=True)
    if skipped := [i for i in indices if "skipped" in json.loads((out_dir / f"{i}.json").read_text())]:
        sys.exit(f"skipped: {skipped}")


if __name__ == "__main__":
    profiles = vio.load_all_profiles(oc.VOCALS_DATA)
    usable = [i for i, p in enumerate(profiles) if p is not None and p.tau.size >= 5
              and rw.TAU_BOT_OK[0] <= p.tau_bot <= rw.TAU_BOT_OK[1]]
    main(Path(sys.argv[1]), [int(a) for a in sys.argv[2:]] or usable)
