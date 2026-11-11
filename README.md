# Bayesian Optimization

A bayesian optimization pipeline with a dedicated backup/persistency-pipeline.

It depends on the [BoFire](https://github.com/experimental-design/bofire) project (depends itself on [BoTorch](https://botorch.org/))

## Workflow

![workflow sketch](docs/Sketch_v2.png)

## Setup

This project uses [uv](https://docs.astral.sh/uv/) to manage the Python environment.

1. Install uv:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Create a virtual environment and install dependencies:

   ```bash
   uv venv
   uv pip install -r requirements.txt
   ```

3. Activate the environment:

   ```bash
   source .venv/bin/activate
   ```

   Or skip activation and run scripts directly with `uv run python your_script.py`.

### Adding dependencies

Add the package to `requirements.txt` (one per line), then re-run:

```bash
uv pip install -r requirements.txt
```

