# Bayesian Optimization

**GitHub:**
[![CI](https://github.com/Mariuuus/Bayesian-Optimization/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Mariuuus/Bayesian-Optimization/actions/workflows/ci.yml?query=branch%3Amain)
[![Coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/Mariuuus/Bayesian-Optimization/python-coverage-comment-action-data/endpoint.json)](https://htmlpreview.github.io/?https://github.com/Mariuuus/Bayesian-Optimization/blob/python-coverage-comment-action-data/htmlcov/index.html)

**GitLab:**
[![pipeline status](https://gitlab.hs-anhalt.de/optimum-antibody/bayesian-optimization/badges/main/pipeline.svg)](https://gitlab.hs-anhalt.de/optimum-antibody/bayesian-optimization/-/pipelines?ref=main)
[![coverage report](https://gitlab.hs-anhalt.de/optimum-antibody/bayesian-optimization/badges/main/coverage.svg)](https://gitlab.hs-anhalt.de/optimum-antibody/bayesian-optimization/-/graphs/main/charts)

A bayesian optimization pipeline with a dedicated backup/persistency-pipeline.

It depends on the [BoFire](https://github.com/experimental-design/bofire) project (depends itself on [BoTorch](https://botorch.org/))

## Workflow

![workflow sketch](docs/Sketch_v2.png)

## Setup

This project uses [uv](https://docs.astral.sh/uv/) to manage Python and all dependencies. Dependencies are declared in `pyproject.toml` and pinned to exact versions in `uv.lock`. Both files are committed.

1. Install uv (other install options: [uv docs](https://docs.astral.sh/uv/getting-started/installation/)):

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Create the environment:

   ```bash
   uv sync
   ```

   This installs the Python version from `.python-version` if it is missing, creates `.venv`, and installs exactly the versions pinned in `uv.lock`.

3. Run the workflow scripts with `uv run`, which keeps the environment in sync automatically:

   ```bash
   uv run python submit-training-data.py
   uv run python train-model.py
   uv run python recommend-experiments.py
   ```

   Alternatively, activate the environment once with `source .venv/bin/activate` and use `python` directly.

### Managing dependencies

```bash
uv add <package>      # add a dependency (updates pyproject.toml and uv.lock)
uv remove <package>   # remove a dependency
uv lock --upgrade     # upgrade all pinned versions within the declared constraints
```

Always commit `pyproject.toml` and `uv.lock` together, and never edit `uv.lock` by hand.
## Run Tests

We use `pytest` to test the library. Therefore, please use 


```
uv run pytest
```

to run the full test suite.

### Add test cases

Please add new test cases only within the `test/` folder. 
> Each file must start with `test*` to be recognized by `pytest`!

## Continuous Integration

The test suite runs on both remotes, on merge/pull requests and on pushes to `main`:

| Remote | Config | Coverage |
| ------ | ------ | -------- |
| GitHub | [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | [python-coverage-comment-action](https://github.com/py-cov-action/python-coverage-comment-action): comments coverage on PRs and stores the badge data on the `python-coverage-comment-action-data` branch |
| GitLab | [`.gitlab-ci.yml`](.gitlab-ci.yml) | parsed from the pytest output, shown in MRs via the Cobertura report |

Both run the same command, so results are identical:

```bash
uv sync --locked
uv run pytest --junitxml=report.xml --cov=. --cov-report=term --cov-report=xml:coverage.xml
```

> The GitHub coverage badge only appears after the first CI run on `main` has created the `python-coverage-comment-action-data` branch.