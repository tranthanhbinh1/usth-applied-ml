"""Score one trained model on the test split and add the results to its MLflow run."""

import importlib
import json
from pathlib import Path

import hydra
import mlflow
from omegaconf import DictConfig

import tracking
from reporting import save_figures, score
from splits import load_split


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    implementation = importlib.import_module(cfg.model.implementation)
    model_dir = Path(cfg.model_dir)
    test = load_split(cfg.data.processed_dir, "test")
    predicted = implementation.predict_test(cfg, model_dir)
    metrics = {
        "validation": json.loads((model_dir / "validation_metrics.json").read_text()),
        "test": score(test["label"], predicted),
    }

    metrics_path = Path("metrics") / f"{cfg.model.name}.json"
    metrics_path.parent.mkdir(exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")

    output_dir = Path("evaluation") / cfg.model.name
    save_figures(test, predicted, list(cfg.data.labels), cfg.seed, output_dir)
    errors = test.assign(predicted=predicted).query("label != predicted")
    errors.to_csv(output_dir / "errors.csv", index=False)

    tracking.connect(cfg.tracking)
    with tracking.resume_run(cfg, model_dir):
        mlflow.log_metrics(
            {
                f"{split}_{name}": v
                for split, scores in metrics.items()
                for name, v in scores.items()
            }
        )
        mlflow.log_artifacts(str(output_dir), "test")


if __name__ == "__main__":
    main()
