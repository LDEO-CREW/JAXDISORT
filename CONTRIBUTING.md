<!-- omit in toc -->
# Contributing to JAXDISORT

Thanks for contributing — improvements to correctness, performance, docs, and examples are all welcome.

**Quick links**
- Docs: https://pythonic-disort.readthedocs.io/en/latest/ (those of PythonicDISORT, which JAXDISORT ports; the math is unchanged)
- Issues: https://github.com/LDEO-CREW/JAXDISORT/issues
- Security concerns: email dh3065@columbia.edu (please do not open a public issue)

<!-- omit in toc -->
## Table of contents
- [Getting set up](#getting-set-up)
- [Running tests](#running-tests)
- [Reporting bugs](#reporting-bugs)
- [Requesting changes](#requesting-changes)
- [Contributing code](#contributing-code)
- [Improving documentation](#improving-documentation)
- [License](#license)

## Getting set up

JAXDISORT targets **Python 3.12+** (as JAX does).

1) Fork the repo and clone your fork:

```bash
git clone https://github.com/<your-username>/JAXDISORT.git
cd JAXDISORT
```

2) Create and activate a virtual environment:

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1
```

3) Install the project in editable mode.

- Minimal runtime deps (installs `numpy`, `scipy` and `jax`)  
  ```bash
  pip install -e .
  ```

- Dev/test deps (adds `pytest` and PythonicDISORT 2.0.3, the reference of `JAX_reference_test.py`)  
  ```bash
  pip install -e ".[pytest]"
  ```

## Running tests

The repo contains verification tests under `pydisotest/`.

Run them like this:

```bash
pip install -e ".[pytest]"
cd pydisotest
pytest                            # JAX_*_test.py except JAX_reference_test.py, as GitHub Actions
pytest --jaxdisort-tests=all      # every test; --jaxdisort-tests=reference adds only JAX_reference_test.py
```

## Reporting bugs

Before opening a new issue:
- Search existing issues (including closed ones).
- Make sure you’re on a recent release.
- Reduce the problem to a minimal reproducible example.

When you open an issue, include:
- What you expected vs what happened.
- A minimal script or notebook cell that reproduces it.
- Your environment: OS, Python version, numpy/scipy/jax versions, CPU or GPU.
- If relevant: number of layers, number of streams, phase function choice, boundary conditions, and any unusual parameter ranges.

### Security

If the bug involves security, privacy, or accidental disclosure (e.g., credentials in logs), **email dh3065@columbia.edu** instead of filing an issue.

## Requesting changes

Feature requests are welcome, but this project is primarily a **numerical/scientific** codebase — proposals should be specific.

A good request includes:
- The use case and why existing functionality isn’t enough.
- A concrete API sketch (function signature, inputs/outputs).
- Any relevant references (papers, equations, DISORT behavior you’re matching).
- A suggestion for how to test/verify it.

For larger changes, please open an issue first so effort doesn’t get wasted.

## Contributing code

### Ground rules
- Keep PRs small and focused.
- Don’t add heavyweight new dependencies lightly. If a dependency is optional, keep it optional.
- If you change numerical behavior, explain *why* and include a verification test.

### Workflow
1) Create a branch from `main`:
   ```bash
   git checkout -b your-branch-name
   ```
2) Make your change with tests.
3) Run:
   - `pytest` from `pydisotest/` (see above)
4) Open a PR:
   - Describe what changed and why.
   - Link the related issue (if any).
   - Mention what you tested locally (and what you couldn’t).

### Style
There’s no strict formatter enforced in this repo. Aim for:
- PEP 8-ish readability
- Clear variable names (this is math-heavy code; clarity beats cleverness)
- Docstrings for user-facing functions

## Improving documentation

The mathematics is documented in PythonicDISORT's Jupyter Notebook (https://pythonic-disort.readthedocs.io/en/latest/Pythonic-DISORT.html), and the usage and differences from PythonicDISORT in the README. Sphinx builds the docstrings into HTML:

```bash
pip install -r docs/requirements.txt
cd docs
make html   # output in docs/_build/html
```

## License

By contributing, you agree that your contributions will be licensed under the project’s MIT license.
