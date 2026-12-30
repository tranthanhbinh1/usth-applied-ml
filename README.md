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

## Switch between data versions

`data-v1` is the original dataset (2,225 articles). `data-v2` drops 101 repeated articles (2,124 left) and was created with `uv run python src/deduplicate.py`.

```bash
git checkout data-v1 && uv run dvc checkout data/raw/bbc-text.csv.dvc
git checkout main && uv run dvc checkout
```

## Start MLflow

```bash
uv run mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --no-serve-artifacts --port 5000
```

Open <http://127.0.0.1:5000>. This step is optional: if the server is unreachable, runs are written directly to the same `mlflow.db`, and appear in the UI the next time it starts. Set `MLFLOW_TRACKING_URI` to use another server.

## Rebuild the models

```bash
uv run dvc repro
```

After `dvc pull`, every stage already matches `dvc.lock`, so this skips all of them. **MLflow stays empty in that case**, because runs are only recorded when a stage executes.

To retrain everything from the raw data and record the runs in MLflow:

```bash
uv run dvc repro --force
```

## Run experiments

```bash
uv run python src/train.py model=logreg model.C=5
uv run python src/train.py --multirun model=logreg model.C=0.5,2,8
uv run dvc exp run -S 'conf/model/logreg.yaml:C=5' evaluate@logreg
uv run dvc metrics show
```

The first two train on the current features and save under `outputs/` or `multirun/`. They never overwrite the pipeline's models.

To rerun every experiment in the report (about 20 minutes), start MLflow, then:

```bash
scripts/run_experiments.sh
uv run dvc exp show --only-changed
```

`src/repeat_splits.py` scores a classical model over 10 random splits. Its runs are in the `bbc-news-repeated-splits` MLflow experiment.

## Tests

```bash
uv run pytest
```
