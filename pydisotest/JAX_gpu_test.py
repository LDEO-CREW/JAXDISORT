import numpy as np
import jax
import jax.numpy as jnp
import JAXDISORT
from math import pi
import pytest

# ======================================================================================================
# Test Problem JAX GPU: the GPU computes what the CPU computes
# ======================================================================================================
# Forward values and forward-mode derivatives on the GPU (cuSOLVER's Jacobi eigensolver for the small symmetric
# eigenproblems, batched LU for the block solves) against the CPU (LAPACK), and a batch of columns under `jax.vmap` on
# the GPU against each column on the CPU. Skipped without a GPU.
# The Jacobi eigensolver is less accurate than LAPACK's (residual 1.1e-14 against 1.4e-15 of the norm): near conservative
# scattering the GPU radiances differ from the CPU's by up to 7e-10 relative (the QR eigensolver would bring them to
# 9e-12 at 3% to 16% of the throughput). JAX's default was kept (2026-12-12) as long as intensities stay accurate to 1%;
# the bound below, 1e-7, is about the accuracy of the single-precision DISORT of Stamnes.

GPUS = [device for device in jax.devices() if device.platform == "gpu"]
pytestmark = pytest.mark.skipif(not GPUS, reason="no GPU")
RTOL = 1e-7


def retrieval_inputs(NLayers=16, tau_bot=10.0, omega_top=0.99999, NQuad=48):
    tau_arr = tau_bot * (np.arange(1, NLayers + 1) / NLayers) ** 2
    ell = np.arange(1536)
    Leg_coeffs_all = (0.95 * 0.9**ell + 0.05 * (-0.3) ** ell)[None, :] * np.linspace(1, 0.97, NLayers)[:, None] ** ell
    return dict(
        tau_arr=tau_arr, omega_arr=np.linspace(omega_top, 0.99, NLayers), Leg_coeffs_all=Leg_coeffs_all,
        f_arr=Leg_coeffs_all[:, NQuad],
    )


def toa_radiances(inputs, NQuad=48):
    u = JAXDISORT.jaxdisort(
        inputs["tau_arr"], inputs["omega_arr"], inputs["Leg_coeffs_all"], 0.8, pi, 0.0, NQuad,
        f_arr=inputs["f_arr"], NT_cor=True, BDRF=[0.06], NFourier=32, interpolate_mu=True,
    )[-1]
    return u(np.linspace(0.2, 0.99, 24), 0.0, np.array([0.5, 2.0]))


def feature_outputs(inputs):
    s_poly_coeffs = np.array([[1.0, 0.3], [2.0, 0.1], [1.5, -0.2]])
    _, flux_up, flux_down, u0, u = JAXDISORT.jaxdisort(
        inputs["tau_arr"], inputs["omega_arr"], inputs["Leg_coeffs_all"], 0.6, 1.3, 1.0, 8,
        f_arr=inputs["f_arr"], NT_cor=True, s_poly_coeffs=s_poly_coeffs, b_pos=0.3, b_neg=0.1, BDRF=[0.3],
    )
    tau = np.array([0.0, 0.3, 1.1, 2.6, 4.5])
    return jnp.concatenate([jnp.ravel(x) for x in (flux_up(tau), *flux_down(tau), u0(tau), u(tau, np.array([0.4, 2.5])))])


def feature_inputs():
    Leg_coeffs_all = np.array([0.85, 0.6, 0.2])[:, None] ** np.arange(24)[None, :]
    return dict(
        tau_arr=np.array([0.7, 2.0, 4.5]), omega_arr=np.array([0.9, 0.8, 0.6]), Leg_coeffs_all=Leg_coeffs_all,
        f_arr=Leg_coeffs_all[:, 8],
    )


def on(device, function, *args):
    with jax.default_device(device):
        args = jax.device_put(args, device)
        return jax.tree_util.tree_map(np.asarray, jax.jit(function)(*args))


def assert_close(gpu, cpu, what):
    for g, c in zip(jax.tree_util.tree_leaves(gpu), jax.tree_util.tree_leaves(cpu)):
        diff = np.max(np.abs(g - c)) / np.max(np.abs(c))
        print(f"{what}: GPU against CPU {diff:.1e}")
        assert diff <= RTOL


@pytest.mark.parametrize("name", ["retrieval", "features"])
def test_gpu_against_cpu(name):
    print()
    function, inputs = {"retrieval": (toa_radiances, retrieval_inputs()), "features": (feature_outputs, feature_inputs())}[name]
    inputs = jax.tree_util.tree_map(jnp.asarray, inputs)
    rng = np.random.default_rng(0)
    tangents = {key: jnp.asarray(rng.normal(size=np.shape(x)) * np.abs(np.asarray(x))) for key, x in inputs.items()}
    tangents["Leg_coeffs_all"] = tangents["Leg_coeffs_all"].at[:, 0].set(0)
    jvp = lambda x, t: jax.jvp(function, (x,), (t,))
    cpu = on(jax.devices("cpu")[0], jvp, inputs, tangents)
    gpu = on(GPUS[0], jvp, inputs, tangents)
    assert_close(gpu, cpu, f"{name} (values, derivatives)")


def test_gpu_columns():
    # Eight columns of different optical thickness and single-scattering albedo, batched on the GPU
    print()
    columns = [retrieval_inputs(tau_bot=tau_bot, omega_top=omega_top) for tau_bot, omega_top in zip(
        np.geomspace(0.5, 60, 8), np.linspace(0.9999, 0.999999, 8)
    )]
    batch = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *columns)
    gpu = on(GPUS[0], jax.vmap(toa_radiances), batch)
    for i, column in enumerate(columns):
        cpu = on(jax.devices("cpu")[0], toa_radiances, jax.tree_util.tree_map(jnp.asarray, column))
        assert_close(gpu[i], cpu, f"column {i}")
