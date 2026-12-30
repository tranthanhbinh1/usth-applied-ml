"""Score a classical model on many random splits, to separate real effects from split luck."""

import hydra
import mlflow
import pandas as pd
from joblib import Parallel, delayed
from omegaconf import DictConfig

import tracking
from classical_model import build_classifier
from features import build_view
from prepare import load_clean_articles, split_articles
from reporting import score


def score_split(cfg: DictConfig, articles: pd.DataFrame, seed: int) -> dict[str, float]:
    splits = split_articles(
        articles, test_size=cfg.data.test_size, validation_size=cfg.data.validation_size, seed=seed
    )
    development = pd.concat([splits["train"], splits["validation"]])
    scores = {}
    for name, fitted_on in (("validation", splits["train"]), ("test", development)):
        view = build_view(fitted_on["text"], splits[name]["text"], cfg.features)
        classifier = build_classifier(cfg.model, seed).fit(view["fit"], fitted_on["label"])
        split_scores = score(splits[name]["label"], classifier.predict(view["eval"]))
        scores |= {f"{name}_{metric}": value for metric, value in split_scores.items()}
    return scores


@hydra.main(version_base="1.3", config_path="../conf", config_name="repeats")
def main(cfg: DictConfig) -> float:
    articles = load_clean_articles(cfg)
    results = pd.DataFrame(
        Parallel(n_jobs=cfg.parallel_jobs)(
            delayed(score_split)(cfg, articles, seed) for seed in range(cfg.repeats)
        )
    )

    tracking.connect(cfg.tracking)
    with mlflow.start_run(run_name=f"{cfg.model.name}-repeated"):
        tracking.log_run_inputs(cfg)
        mlflow.set_tag("processed_data_md5", "not used: splits are drawn in memory")
        mlflow.log_params({"repeats": cfg.repeats, "articles": len(articles)})
        mlflow.log_metrics(results.mean().add_suffix("_mean").to_dict())
        mlflow.log_metrics(results.std().add_suffix("_std").to_dict())
        mlflow.log_table(results.rename_axis("seed").reset_index(), "scores_by_seed.json")
    return float(results["validation_macro_f1"].mean())


if __name__ == "__main__":
    main()
