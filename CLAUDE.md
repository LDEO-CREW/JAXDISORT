# CLAUDE.md

Branch `retrieval` of JAXDISORT: `main` (the solver, `jaxdisort`) plus the optimal-estimation retrieval of r_e(τ) built on
it.

## Read first
- `docs/RETRIEVAL.md`: the method, its non-obvious choices with their evidence, the open questions. Code comments cite
  its sections.
- `docs/PORT_NOTES.md`, *Stage 2*: status, the user's decisions and the measurements behind them.
- `docs/LAYERING_AND_STREAMS.md`: the layering and stream errors, and the corrected forward.

## Commands
The environment is `~/.venvs/jaxdisort`. The package is named `JAXDISORT` on every branch, so run with
`PYTHONPATH=src`.
```bash
JAX_PLATFORMS=cpu PYTHONPATH=src ~/.venvs/jaxdisort/bin/python -m pytest -q pydisotest     # the fast suite
# the retrieval test: the 12 test profiles end to end, then the analysis and the figures (3 min on a GPU,
# without JAX_PLATFORMS=cpu; about 20 on 12 cores; needs the workspace data)
JAX_PLATFORMS=cpu PYTHONPATH=src ~/.venvs/jaxdisort/bin/python -m pytest -q pydisotest/retrieval_test.py
PYTHONPATH=src ~/.venvs/jaxdisort/bin/python scripts/retrieval_worker.py <index> <out_prefix>   # one profile
PYTHONPATH=src ~/.venvs/jaxdisort/bin/python scripts/retrieval_campaign.py <out_dir> [<index> ...]   # default: all 125, on the GPU
```

## Data and runs
- `osse_config` defines the observing system and the data paths: by default the workspace's `data/` (the optics table,
  the truth radiances, the VOCALS truth bundle). `osse_config.signature()` gates every cache.
- A retrieval runs on one pinned CPU core (`runtime_setup`), in float64, with the persistent compilation cache on.
  A process holds at most `vm.max_map_count` memory mappings, a few dozen compiles: release compiled code between
  configurations (`RetrievalForward.release_compiled`).
- Run outputs and study scripts live outside the repository, in the workspace's `stage2_runs/`.

## Conventions
- Comments cite `RETRIEVAL.md` sections by name; no history notes.
- The solver is `main`'s. Make a change to it on each branch (`main`, `f32`, `retrieval`) separately; never merge `main`
  into this one.
- A change to numerical behaviour needs a verification test.
