"""Pipeline gate: check the raw dataset and save a report before anything is trained."""

import json
import sys
from pathlib import Path

import hydra
import pandas as pd
import pandera.pandas as pa
from omegaconf import DictConfig


def build_schema(text_column: str, label_column: str, labels: list[str]) -> pa.DataFrameSchema:
    not_blank = pa.Check(lambda texts: texts.str.strip().ne(""), name="not_blank")
    return pa.DataFrameSchema(
        {
            text_column: pa.Column(str, not_blank, nullable=False),
            label_column: pa.Column(str, pa.Check.isin(labels), nullable=False),
        },
        strict=True,
    )


def find_failures(articles: pd.DataFrame, schema: pa.DataFrameSchema) -> list[dict]:
    try:
        schema.validate(articles, lazy=True)
    except pa.errors.SchemaErrors as error:
        columns = ["column", "check", "failure_case", "index"]
        return json.loads(error.failure_cases[columns].to_json(orient="records"))
    return []


def build_report(articles: pd.DataFrame, text_column: str, failures: list[dict]) -> dict:
    duplicated = (
        int(articles[text_column].duplicated().sum()) if text_column in articles.columns else None
    )
    return {
        "passed": not failures,
        "rows": len(articles),
        "duplicated_texts": duplicated,
        "failures": failures,
    }


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    articles = pd.read_csv(cfg.data.raw_path)
    schema = build_schema(cfg.data.text_column, cfg.data.label_column, list(cfg.data.labels))
    report = build_report(articles, cfg.data.text_column, find_failures(articles, schema))

    report_path = Path(cfg.data.validation_report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")

    if not report["passed"]:
        sys.exit(f"Validation failed with {len(report['failures'])} errors: see {report_path}")


if __name__ == "__main__":
    main()
