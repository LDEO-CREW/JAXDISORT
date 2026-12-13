import jax

# This version of JAXDISORT computes in single precision, except its eigenproblems (double precision, as in Stamnes'
# DISORT). These change JAX's configuration for the whole process: explicitly requested float64 arrays are honored
# although `jax_enable_x64` is off, and float32 matrix products are not reduced to TensorFloat-32 on GPUs.
jax.config.update("jax_explicit_x64_dtypes", "allow")
jax.config.update("jax_default_matmul_precision", "highest")

from JAXDISORT import subroutines  # noqa: E402, F401
from JAXDISORT.jaxdisort import jaxdisort  # noqa: E402

pydisort = jaxdisort  # Drop-in name of PythonicDISORT's solver
