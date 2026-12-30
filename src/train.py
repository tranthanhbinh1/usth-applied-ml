"""Train one model, score it on the validation split and record the run in MLflow."""

import importlib
import json
from pathlib import Path

import hydra
import mlflow
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

import tracking
from reporting import save_figures, score
from splits import load_split


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> float:
    implementation = importlib.import_module(cfg.model.implementation)
    run_dir = Path(HydraConfig.get().runtime.output_dir)
    model_dir = Path(cfg.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    tracking.connect(cfg.tracking)
    with mlflow.start_run(run_name=cfg.model.name) as run:
        tracking.log_run_inputs(cfg)
        predicted = implementation.fit(cfg, model_dir)

        validation = load_split(cfg.data.processed_dir, "validation")
        metrics = score(validation["label"], predicted)
        mlflow.log_metrics({f"validation_{name}": value for name, value in metrics.items()})
        (model_dir / "validation_metrics.json").write_text(json.dumps(metrics) + "\n")

        figures_dir = run_dir / "validation"
        save_figures(validation, predicted, list(cfg.data.labels), cfg.seed, figures_dir)
        mlflow.log_artifacts(str(figures_dir), "validation")
        mlflow.log_artifacts(str(run_dir / ".hydra"), "hydra")
        tracking.save_run_reference(run.info.run_id, model_dir)
        implementation.log_model(cfg, model_dir)
    return metrics["macro_f1"]


if __name__ == "__main__":
    main()
