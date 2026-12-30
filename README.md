# BBC news classification: a reproducible MLOps chain

Classifies BBC articles into business, entertainment, politics, sport and tech.
Git versions the code, Hydra configures runs, DVC versions data and runs the pipeline, and MLflow records experiments.

## Install

Requires [uv](https://docs.astral.sh/uv/), which installs Python 3.11 and the locked dependencies:

```bash
uv sync --locked
```

## Restore the data

Unzip the supplied DVC remote folder, then point this clone at it. The path stays in `.dvc/config.local`, outside Git.

```bash
uv run dvc remote add --local -d storage /absolute/path/to/usth-applied-ml-dvc-remote
uv run dvc pull
```
