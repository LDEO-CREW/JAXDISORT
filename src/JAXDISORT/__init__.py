import jax

# JAXDISORT is written and verified in double precision, like PythonicDISORT. This changes JAX's default
# dtypes for the whole process.
jax.config.update("jax_enable_x64", True)

from JAXDISORT import subroutines  # noqa: E402, F401
from JAXDISORT.jaxdisort import jaxdisort  # noqa: E402

pydisort = jaxdisort  # Drop-in name of PythonicDISORT's solver
