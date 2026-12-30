"""Connect each MLflow run to the Git commit and the DVC data hashes it came from."""

import json
import logging
import subprocess
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import mlflow
import yaml
from mlflow.exceptions import MlflowException
from omegaconf import DictConfig, OmegaConf

RUN_FILE = "mlflow_run.json"
VERSIONED_INPUTS = ("src", "conf", "dvc.yaml", "data/raw")

logger = logging.getLogger(__name__)


def resolve_tracking_uri(uri: str, fallback_uri: str, timeout_seconds: float) -> str:
    if not uri.startswith("http"):
        return uri
    try:
        with urlopen(f"{uri.rstrip('/')}/health", timeout=timeout_seconds):
            return uri
    except (URLError, TimeoutError):
        logger.warning("MLflow server %s is unreachable, using %s", uri, fallback_uri)
        return fallback_uri


def connect(tracking: DictConfig) -> None:
    mlflow.set_tracking_uri(
        resolve_tracking_uri(tracking.uri, tracking.fallback_uri, tracking.timeout_seconds)
    )
    mlflow.set_experiment(tracking.experiment)


def git_output(*arguments: str) -> str | None:
    result = subprocess.run(["git", *arguments], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def raw_data_hash(raw_path: str) -> str:
    return yaml.safe_load(Path(f"{raw_path}.dvc").read_text())["outs"][0]["md5"]


def processed_data_hash(processed_dir: str) -> str:
    outputs = yaml.safe_load(Path("dvc.lock").read_text())["stages"]["prepare"]["outs"]
    return next(output["md5"] for output in outputs if output["path"] == processed_dir)


def provenance_tags(cfg: DictConfig) -> dict[str, str]:
    return {
        "git_commit": git_output("rev-parse", "HEAD") or "unknown",
        "git_dirty": str(bool(git_output("status", "--porcelain", "--", *VERSIONED_INPUTS))),
        "raw_data_md5": raw_data_hash(cfg.data.raw_path),
        "processed_data_md5": processed_data_hash(cfg.data.processed_dir),
        "model": cfg.model.name,
    }


def flatten(values: dict, prefix: str = "") -> dict[str, object]:
    flat: dict[str, object] = {}
    for key, value in values.items():
        if isinstance(value, dict):
            flat |= flatten(value, f"{prefix}{key}.")
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def log_run_inputs(cfg: DictConfig) -> None:
    sections = {
        name: OmegaConf.to_container(cfg[name], resolve=True)
        for name in ("data", "preprocessing", "features", "model")
    }
    mlflow.log_params(flatten(sections) | {"seed": cfg.seed})
    mlflow.set_tags(provenance_tags(cfg))


def save_run_reference(run_id: str, model_dir: Path) -> None:
    (model_dir / RUN_FILE).write_text(json.dumps({"run_id": run_id}) + "\n")


def resume_run(cfg: DictConfig, model_dir: Path) -> mlflow.ActiveRun:
    """Reopen the training run, or start a new one if this server has never seen it."""
    run_id = json.loads((model_dir / RUN_FILE).read_text())["run_id"]
    try:
        mlflow.get_run(run_id)
    except MlflowException:
        run = mlflow.start_run(run_name=f"{cfg.model.name}-restored")
        log_run_inputs(cfg)
        mlflow.set_tag("restored_from_run", run_id)
        return run
    return mlflow.start_run(run_id=run_id)
