import os

import jax

# Persist compiled kernels across test runs (a test run otherwise recompiles every configuration)
jax.config.update(
    "jax_compilation_cache_dir",
    os.environ.get("JAXDISORT_COMPILATION_CACHE", os.path.expanduser("~/.cache/jaxdisort_compilation")),
)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.5)
