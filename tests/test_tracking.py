import subprocess

import mlflow
import pytest
from omegaconf import OmegaConf

import tracking

UNREACHABLE = "http://127.0.0.1:9"


def test_unreachable_server_falls_back_to_the_local_uri():
    assert tracking.resolve_tracking_uri(UNREACHABLE, "sqlite:///x.db", 1) == "sqlite:///x.db"


def test_local_uri_is_used_as_given():
    assert tracking.resolve_tracking_uri("sqlite:///a.db", "sqlite:///b.db", 1) == "sqlite:///a.db"


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q"], check=True)
    (tmp_path / "raw.csv.dvc").write_text("outs:\n- md5: raw-hash\n  path: raw.csv\n")
    (tmp_path / "dvc.lock").write_text(
        "stages:\n  prepare:\n    outs:\n    - path: processed\n      md5: processed-hash\n"
    )
    cfg = OmegaConf.create(
        {
            "seed": 1,
            "data": {"raw_path": "raw.csv", "processed_dir": "processed"},
            "preprocessing": {},
            "features": {},
            "model": {"name": "logreg", "C": 2},
            "tracking": {
                "experiment": "test",
                "uri": f"sqlite:///{tmp_path}/mlflow.db",
                "fallback_uri": "",
                "timeout_seconds": 1,
            },
        }
    )
    previous_uri = mlflow.get_tracking_uri()
    tracking.connect(cfg.tracking)
    yield cfg, tmp_path
    mlflow.set_tracking_uri(previous_uri)


def test_known_run_is_reopened(project):
    cfg, model_dir = project
    with mlflow.start_run() as original:
        tracking.save_run_reference(original.info.run_id, model_dir)
    with tracking.resume_run(cfg, model_dir) as resumed:
        assert resumed.info.run_id == original.info.run_id


def test_unknown_run_is_replaced_and_keeps_its_provenance(project):
    cfg, model_dir = project
    tracking.save_run_reference("0" * 32, model_dir)
    with tracking.resume_run(cfg, model_dir) as run:
        run_id = run.info.run_id
    tags = mlflow.get_run(run_id).data.tags
    assert tags["restored_from_run"] == "0" * 32
    assert tags["raw_data_md5"] == "raw-hash"
    assert tags["processed_data_md5"] == "processed-hash"
