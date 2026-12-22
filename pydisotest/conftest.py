import inspect
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

# Persist compiled kernels across test runs (a test run otherwise recompiles every configuration)
jax.config.update(
    "jax_compilation_cache_dir",
    os.environ.get("JAXDISORT_COMPILATION_CACHE", os.path.expanduser("~/.cache/jaxdisort_compilation")),
)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.5)
# Every test computes on the CPU unless it places its inputs on a GPU itself (JAX_gpu_test.py)
jax.config.update("jax_default_device", jax.devices("cpu")[0])


@pytest.fixture(autouse=True)
def _release_compiled_code():
    """Frees the compiled kernels after each test: a process can hold only `vm.max_map_count` memory mappings,
    which the hundreds of compilations of the whole suite would otherwise exhaust (an abort); the persistent compilation
    cache makes recompiling cheap."""
    yield
    jax.clear_caches()


def pytest_addoption(parser):
    parser.addoption(
        "--jaxdisort-mode",
        default="eager",
        choices=("eager", "jit", "vmap", "bench"),
        help="eager (default): the tests as they are. jit / vmap: every evaluation of an output function of every"
        " `jaxdisort` call is repeated with the float inputs (and evaluation points) traced, under `jax.jit` or under"
        " `jax.vmap` over two columns (the second with `tau_arr` scaled by 1.001), and must agree with the eager"
        " evaluation to 1e-11 (relative to the largest eager value; 1e-14 absolute); the tests then check the eager values."
        " bench: every untraced `jaxdisort` call is also timed, warm (after compilation), against PythonicDISORT 2.0.3"
        " with the same arguments (the solve and an evaluation of the fluxes and intensities), both eager and compiled"
        " as one `jax.jit` function of its nonzero float inputs; see --jaxdisort-bench-out.",
    )
    parser.addoption("--jaxdisort-bench-out", default="jaxdisort_bench.json", help="Output file of --jaxdisort-mode=bench.")
    parser.addoption(
        "--jaxdisort-tests",
        default="jax",
        choices=("jax", "reference", "all"),
        help="jax (default; GitHub Actions): JAX_*_test.py except JAX_reference_test.py, and the fast tests of the"
        " retrieval (layers_test.py, retrieval_oe_test.py). reference: these and JAX_reference_test.py. all: every"
        " *_test.py, including the tests of PythonicDISORT and the retrieval test (retrieval_test.py: about 30 minutes on"
        " 8 cores, 20 with a GPU, with the workspace data). Test files named on the command line always run.",
    )


def pytest_ignore_collect(collection_path, config):
    name, tests = collection_path.name, config.getoption("--jaxdisort-tests")
    if tests != "all" and name.endswith("_test.py"):
        fast = name.startswith("JAX_") or name in ("layers_test.py", "retrieval_oe_test.py")
        return not fast or (tests == "jax" and name == "JAX_reference_test.py") or None


def pytest_configure(config):
    mode = config.getoption("--jaxdisort-mode")
    if mode in ("jit", "vmap"):
        import JAXDISORT

        JAXDISORT.jaxdisort = JAXDISORT.pydisort = _traced_jaxdisort(JAXDISORT.jaxdisort, mode)
    elif mode == "bench":
        import JAXDISORT

        JAXDISORT.jaxdisort = JAXDISORT.pydisort = _timed_jaxdisort(JAXDISORT.jaxdisort)


_BENCH = []


def pytest_runtest_setup(item):
    _BENCH_CONTEXT["test"] = item.nodeid


_BENCH_CONTEXT = {}


def pytest_sessionfinish(session):
    if session.config.getoption("--jaxdisort-mode") != "bench" or not _BENCH:
        return
    def stats(key):
        entries = [entry for entry in _BENCH if isinstance(entry[key], float)]
        ratios = np.array([entry[key] / entry["PythonicDISORT_s"] for entry in entries])
        return dict(
            calls=len(entries), geometric_mean_ratio=float(np.exp(np.mean(np.log(ratios)))),
            median_ratio=float(np.median(ratios)), max_ratio=float(np.max(ratios)), slower_calls=int(np.sum(ratios > 1)),
        )

    summary = dict(
        eager=stats("JAXDISORT_s"), jit=stats("JAXDISORT_jit_s"),
        jit_failures=sum(not isinstance(entry["JAXDISORT_jit_s"], float) for entry in _BENCH),
        threads=dict((name, os.environ.get(name)) for name in ("XLA_FLAGS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")),
    )
    with open(session.config.getoption("--jaxdisort-bench-out"), "w") as file:
        json.dump(dict(summary=summary, calls=_BENCH), file, indent=1)
    print("\nJAXDISORT / PythonicDISORT warm time (eager; one jitted call):", json.dumps(summary))


def _timed_jaxdisort(real):
    """`jaxdisort` which also times each untraced call against PythonicDISORT (see `pytest_addoption`)."""
    from JAXDISORT.subroutines import _is_concrete
    import PythonicDISORT

    signature = inspect.signature(real)

    def evaluate(outputs, tau_arr, interpolate_mu, wait=True):
        tau = np.linspace(0, np.atleast_1d(tau_arr)[-1], 5)
        values = [outputs[1](tau), *outputs[2](tau)]
        if len(outputs) == 5:
            values.append(outputs[4](np.array([-0.7, -0.2, 0.3, 0.9]), tau, np.array([0.0, 1.0])) if interpolate_mu
                          else outputs[4](tau, np.array([0.0, 1.0])))
        return [np.asarray(value) for value in values] if wait else values  # NumPy: waits for the computation

    def compiled_call(inputs):
        """The solve and `evaluate` as one jitted function of the nonzero float inputs, which are traced as in
        `_traced_jaxdisort`, and those inputs; a zero input stays a constant, as it typically is in a user's function."""
        BDRF = inputs["BDRF"]
        with_callables = (
            callable(BDRF) or any(map(callable, BDRF)) or callable(inputs["b_pos"]) or callable(inputs["b_neg"])
        )
        names = [name for name in _FLOAT_INPUTS if not callable(inputs[name]) and np.any(np.asarray(inputs[name]) != 0)]
        if not np.asarray(inputs["I0"]) > 0:
            names = [name for name in names if name not in ("I0", "mu0")]
        if with_callables:
            names = [name for name in names if name not in ("mu0", "phi0")]
        traced = {name: jnp.asarray(inputs[name], dtype=float) for name in names}
        if not callable(BDRF):
            traced["BDRF"] = {i: jnp.asarray(m, dtype=float) for i, m in enumerate(BDRF) if not callable(m) and np.any(m)}

        def run(traced):
            new_inputs = dict(inputs, **{name: value for name, value in traced.items() if name != "BDRF"})
            if "BDRF" in traced:
                new_inputs["BDRF"] = [traced["BDRF"].get(i, m) for i, m in enumerate(BDRF)]
            return evaluate(real(**new_inputs), inputs["tau_arr"], inputs["interpolate_mu"], wait=False)

        return jax.jit(run), traced

    def best_time(function):
        times, start = [], time.perf_counter()
        while len(times) < 3 or (time.perf_counter() - start < 0.3 and len(times) < 50):
            t0 = time.perf_counter()
            function()
            times.append(time.perf_counter() - t0)
        return min(times)

    def wrapper(*args, **kwargs):
        outputs = real(*args, **kwargs)
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        inputs = dict(bound.arguments)
        if _is_concrete(*[value for value in inputs.values() if not callable(value) and not isinstance(value, list)]):
            try:
                evaluate(outputs, inputs["tau_arr"], inputs["interpolate_mu"])  # Compiles the evaluation kernels
                jax_s = best_time(lambda: evaluate(real(**inputs), inputs["tau_arr"], inputs["interpolate_mu"]))
                py_s = best_time(lambda: evaluate(PythonicDISORT.pydisort(**inputs), inputs["tau_arr"], inputs["interpolate_mu"]))
            except Exception:  # E.g. evaluation points outside a test's atmosphere; the test itself is unaffected
                return outputs
            try:
                function, traced = compiled_call(inputs)
                jax.block_until_ready(function(traced))  # Compiles
                jit_s = best_time(lambda: jax.block_until_ready(function(traced)))
            except Exception as error:  # Recorded, e.g. a user function which cannot be traced
                jit_s = repr(error)[:200]
            _BENCH.append(dict(
                test=_BENCH_CONTEXT.get("test"), NQuad=inputs["NQuad"], NLayers=int(np.size(inputs["tau_arr"])),
                interpolate_mu=bool(inputs["interpolate_mu"]), JAXDISORT_s=jax_s, PythonicDISORT_s=py_s,
                JAXDISORT_jit_s=jit_s,
            ))
        return outputs

    return wrapper


# ------------------------------------------------ The traced modes of the tests ------------------------------------------------

_FLOAT_INPUTS = ("tau_arr", "omega_arr", "Leg_coeffs_all", "f_arr", "s_poly_coeffs", "radii_arr", "mu0", "I0", "phi0", "b_pos", "b_neg")
_RTOL = 1e-11  # Rounding: XLA fuses the traced computation differently from the eager kernels
_ATOL = 1e-14  # E.g. the difference of two O(1) beams which is exactly 0 on the eager shortcut without delta-M


def _traced_jaxdisort(real, mode):
    """`jaxdisort` whose output functions also evaluate every call traced (see `pytest_addoption`), unless the test
    traces the call itself."""
    from JAXDISORT.subroutines import _is_concrete

    signature = inspect.signature(real)

    def wrapper(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        inputs = dict(bound.arguments)
        outputs = real(**inputs)  # The checks, the warnings and the reference values
        if not _is_concrete(inputs):
            return outputs
        BDRF = inputs["BDRF"]
        with_callables = (
            callable(BDRF) or any(map(callable, BDRF)) or callable(inputs["b_pos"]) or callable(inputs["b_neg"])
        )
        names = [name for name in _FLOAT_INPUTS if not callable(inputs[name])]
        if not np.asarray(inputs["I0"]) > 0:  # Without a beam: a traced I0 would be taken to be a beam
            names = [name for name in names if name not in ("I0", "mu0")]
        if with_callables:  # The test callables are NumPy functions, which need concrete arguments
            names = [name for name in names if name not in ("mu0", "phi0")]
        traced = {name: jnp.asarray(inputs[name], dtype=float) for name in names}
        if not callable(BDRF):
            traced["BDRF"] = {i: jnp.asarray(mode_, dtype=float) for i, mode_ in enumerate(BDRF) if not callable(mode_)}
        if mode == "vmap":
            traced = jax.tree_util.tree_map(lambda x: jnp.stack([x, x]), traced)
            if "tau_arr" in traced:
                traced["tau_arr"] = traced["tau_arr"].at[1].multiply(1.001)

        def solve(traced):
            new_inputs = dict(inputs, **{name: value for name, value in traced.items() if name != "BDRF"})
            if "BDRF" in traced:
                new_inputs["BDRF"] = [traced["BDRF"].get(i, mode_) for i, mode_ in enumerate(BDRF)]
            return real(**new_inputs)

        compiled = {}

        def proxy(path, eager_function, point_names):
            """The output function at `path` (index into the outputs, then attribute names), whose first arguments
            are the evaluation points `point_names`."""

            def evaluate(*args, **kwargs):
                reference = eager_function(*args, **kwargs)
                if not _is_concrete(args):  # The test traces the evaluation points itself
                    return reference
                points, rest = args[: len(point_names)], args[len(point_names) :]
                traced_points = {
                    i: jnp.asarray(point, dtype=float)
                    for i, (name, point) in enumerate(zip(point_names, points))
                    if name == "tau" or not with_callables
                }
                static_points = tuple((i, np.asarray(p).tobytes(), np.shape(p)) for i, p in enumerate(points) if i not in traced_points)
                key = (path, len(points), rest, tuple(sorted(kwargs.items())), static_points)
                if key not in compiled:

                    def run(traced, traced_points):
                        output = solve(traced)
                        function = output[path[0]]
                        for attr in path[1:]:
                            function = getattr(function, attr)
                        return function(*[traced_points.get(i, p) for i, p in enumerate(points)], *rest, **kwargs)

                    compiled[key] = jax.jit(run) if mode == "jit" else jax.jit(jax.vmap(run, in_axes=(0, None)))
                value = compiled[key](traced, traced_points)
                if mode == "vmap":
                    value = jax.tree_util.tree_map(lambda x: x[0], value)
                for v, r in zip(jax.tree_util.tree_leaves(value), jax.tree_util.tree_leaves(reference)):
                    v, r = np.asarray(v), np.asarray(r)
                    scale = np.max(np.abs(r), initial=0)
                    assert v.shape == r.shape
                    assert np.all(np.abs(v - r) <= _RTOL * scale + _ATOL), (
                        f"{mode} differs from eager by {np.max(np.abs(v - r)):.1e} (largest value {scale:.1e}) at {path}"
                    )
                return reference

            for attr in ("tau_arr", "__doc__"):
                if hasattr(eager_function, attr):
                    setattr(evaluate, attr, getattr(eager_function, attr))
            if hasattr(eager_function, "_act_dscale_reclassification"):
                evaluate._act_dscale_reclassification = proxy(
                    path + ("_act_dscale_reclassification",), eager_function._act_dscale_reclassification, ("tau",)
                )
            if hasattr(eager_function, "_at_quad_nodes"):
                evaluate._at_quad_nodes = proxy(path + ("_at_quad_nodes",), eager_function._at_quad_nodes, ("tau",))
            return evaluate

        at_mu = inputs["interpolate_mu"]
        point_names = {1: ("tau",), 2: ("tau",), 3: ("mu", "tau") if at_mu else ("tau",), 4: ("mu", "tau", "phi") if at_mu else ("tau", "phi")}
        return (outputs[0],) + tuple(proxy((i,), outputs[i], point_names[i]) for i in range(1, len(outputs)))

    return wrapper
