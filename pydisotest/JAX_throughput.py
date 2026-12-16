"""Throughput of JAXDISORT on columns of the cloud-retrieval configuration, batched with `jax.vmap`.

Each column: 16 layers graded toward the cloud top, 48 streams, 32 Fourier modes, a two-term Henyey-Greenstein phase
function with 1536 moments, delta-M scaling with NT corrections, a Lambertian surface, and radiances at the top of the
atmosphere at 24 polar angles and 2 azimuths. The forward model and a 7-parameter forward-mode Jacobian (the
retrieval state) are timed after compilation, for a sweep of batch sizes, with PythonicDISORT 2.0.3 on one
column for reference.

Usage: python pydisotest/JAX_throughput.py --device {cpu,gpu} [--threads N] [--batches 1 8 64 256] [--out FILE]
The device and thread count are fixed before JAX is imported.
"""
import argparse
import json
import os
import time

parser = argparse.ArgumentParser()
parser.add_argument("--device", choices=("cpu", "gpu"), required=True)
parser.add_argument("--threads", type=int, default=0, help="CPU threads (0: all)")
parser.add_argument("--batches", type=int, nargs="+", default=[1, 8, 64, 256])
parser.add_argument("--NLayers", type=int, default=16)
parser.add_argument("--repeats", type=int, default=3)
parser.add_argument("--out", default=None)
parser.add_argument("--eigh", choices=("default", "QR", "JACOBI"), default="default",
                    help="Implementation of jax.lax.linalg.eigh (on GPUs the default for small matrices is JACOBI)")
args = parser.parse_args()

os.environ["JAX_PLATFORMS"] = "cpu" if args.device == "cpu" else "cuda"
if args.device == "cpu" and args.threads:
    os.environ["XLA_FLAGS"] = f"--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads={args.threads}"
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = str(args.threads)

import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
if args.eigh != "default":  # Selects the eigensolver of the eigenproblems of JAXDISORT
    import functools
    jax.lax.linalg.eigh = functools.partial(jax.lax.linalg.eigh, implementation=getattr(jax.lax.linalg.EighImplementation, args.eigh))
import JAXDISORT  # noqa: E402
from math import pi  # noqa: E402

NQuad, NFourier, NLeg_all = 48, 32, 1536
mu_views = np.linspace(0.2, 0.99, 24)
phi_views = np.array([0.5, 2.0])
Nstate = 7


def column(seed):
    rng = np.random.default_rng(seed)
    L = args.NLayers
    tau_arr = rng.uniform(1, 60) * (np.arange(1, L + 1) / L) ** 2
    ell = np.arange(NLeg_all)
    g = rng.uniform(0.85, 0.9)
    Leg_coeffs_all = (0.95 * g**ell + 0.05 * (-0.3) ** ell)[None, :] * np.linspace(1, 0.97, L)[:, None] ** ell
    omega_arr = 1 - np.geomspace(1e-6, 1e-3, L) * rng.uniform(0.5, 2)
    return tau_arr, omega_arr, Leg_coeffs_all


def toa(tau_arr, omega_arr, Leg_coeffs_all):
    u = JAXDISORT.jaxdisort(
        tau_arr, omega_arr, Leg_coeffs_all, 0.8, pi, 0.0, NQuad,
        f_arr=Leg_coeffs_all[:, NQuad], NT_cor=True, BDRF=[0.06], NFourier=NFourier, interpolate_mu=True,
    )[-1]
    return jnp.ravel(u(mu_views, 0.0, phi_views))


def jacobian(tau_arr, omega_arr, Leg_coeffs_all, directions):
    """Derivatives of the radiances along `Nstate` directions in (log tau_arr, logit omega_arr) space."""
    def radiances(x):
        return toa(jnp.exp(x[: tau_arr.size]), jax.nn.sigmoid(x[tau_arr.size :]), Leg_coeffs_all)
    x = jnp.concatenate([jnp.log(tau_arr), jnp.log(omega_arr / (1 - omega_arr))])
    return jax.vmap(lambda v: jax.jvp(radiances, (x,), (v,))[1], out_axes=1)(directions)


def timed(function, *inputs):
    t0 = time.perf_counter()
    jax.block_until_ready(function(*inputs))
    compile_s = time.perf_counter() - t0
    times = []
    for _ in range(args.repeats):
        t0 = time.perf_counter()
        jax.block_until_ready(function(*inputs))
        times.append(time.perf_counter() - t0)
    return compile_s, min(times)


device = jax.devices()[0]
results = dict(device=str(device), threads=args.threads or os.cpu_count(), NLayers=args.NLayers, eigh=args.eigh, runs=[])
forward = jax.jit(jax.vmap(toa))
jac = jax.jit(jax.vmap(jacobian, in_axes=(0, 0, 0, None)))
directions = jnp.asarray(np.random.default_rng(0).normal(size=(Nstate, 2 * args.NLayers)))
for B in args.batches:
    tau_arr, omega_arr, Leg_coeffs_all = (jnp.asarray(np.stack(x)) for x in zip(*(column(seed) for seed in range(B))))
    entry = dict(batch=B)
    for name, function, inputs in (
        ("forward", forward, (tau_arr, omega_arr, Leg_coeffs_all)),
        ("jacobian", jac, (tau_arr, omega_arr, Leg_coeffs_all, directions)),
    ):
        try:
            compile_s, run_s = timed(function, *inputs)
            entry[name] = dict(compile_s=compile_s, s=run_s, columns_per_s=B / run_s)
        except Exception as error:  # Out of memory at large batches
            entry[name] = dict(error=f"{type(error).__name__}: {str(error)[:200]}")
    if device.platform == "gpu":
        entry["peak_GB"] = device.memory_stats()["peak_bytes_in_use"] / 1e9
    results["runs"].append(entry)
    print(json.dumps(entry), flush=True)

# PythonicDISORT on one column, for reference
try:
    import PythonicDISORT

    tau_arr, omega_arr, Leg_coeffs_all = column(0)
    def reference():
        u = PythonicDISORT.pydisort(
            tau_arr, omega_arr, Leg_coeffs_all, 0.8, pi, 0.0, NQuad,
            f_arr=Leg_coeffs_all[:, NQuad], NT_cor=True, BDRF=[0.06], NFourier=NFourier, interpolate_mu=True,
        )[-1]
        return u(mu_views, 0.0, phi_views)
    reference()
    times = []
    for _ in range(args.repeats):
        t0 = time.perf_counter()
        reference()
        times.append(time.perf_counter() - t0)
    results["PythonicDISORT_forward_s_per_column"] = min(times)
    print(json.dumps(dict(PythonicDISORT_forward_s_per_column=min(times))), flush=True)
except ImportError:
    pass

if args.out:
    with open(args.out, "w") as file:
        json.dump(results, file, indent=1)
