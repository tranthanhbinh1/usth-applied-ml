---
title: "An MLOps chain for document classification"
subtitle: "USTH MLOps M2 2026 · [LASTNAME Firstname] · [Student ID]"
date: "30 December 2026"
lang: en
---

## 1. Description of the project

The task is to classify BBC news articles into five topics: business, entertainment, politics, sport and tech. The starting point was one CSV file and two scripts with parameters written in the code, no record of past runs and no instructions. The goal was not the best accuracy but a chain that anyone can clone, rebuild and trace.

The original dataset has 2,225 articles. The final version has 2,124, after repeated articles were removed (chapter 3). Classes are fairly balanced, from 347 tech to 503 business articles, so accuracy and macro F1 stay close. Macro F1 is the main metric because it gives every topic the same weight.

![Architecture of the chain. Hydra supplies parameters, DVC decides what must run and stores data, MLflow records each run, and Git ties the versions together.](figures/architecture.svg)

Three models are compared: Logistic Regression and Multinomial Naive Bayes on TF-IDF features, and a bidirectional LSTM. BERT was not run. No GPU was available, and one more expensive model would not have tested the chain any further. The reference score (99.60%) is used only as context.

**Reading the inherited scripts was useful in itself.** `Main_DL.py` maps labels such as `"Sport"`, while the file contains `sport`, so no article receives a label. It also chooses its best epoch on the test set and builds its vocabulary from all articles, including the test ones. The new code corrects all three.

## 2. The tools and why they are needed

| Tool | What it does here | Problem it removes |
|---|---|---|
| Git | Versions code, configuration and data pointers | "Which version of the script gave this result?" |
| Hydra | Holds every parameter in `conf/`, with command-line overrides and sweeps | Values hidden in code and edited by hand |
| DVC | Stores data and models by content hash, and reruns only outdated stages | Untracked data files and steps run in the wrong order |
| MLflow | Records parameters, metrics, figures and models for each run | Results lost in a terminal or copied by hand |
| Pandera | Checks the raw data before training | Bad data silently producing a bad model |

**How they divide the work.** Git and DVC describe a *state* of the project: this code, this configuration and this data give these outputs. MLflow describes a *history*: what was tried, including runs that were never kept. Hydra feeds both.

**Where they overlap.** DVC and MLflow can both compare experiments. I use DVC for results that belong to a commit and MLflow for exploration, where most runs are discarded. Hydra and DVC also both manage parameters, which could have created two sources of truth. Chapter 4 explains how this is avoided. Finally, both DVC and MLflow store models. The DVC copy is the reference, since `dvc.lock` ties it to a commit; the MLflow copy is for inspecting a run.

## 3. Data and preprocessing

### Preprocessing

Each article is lowercased and split into tokens. Stop words and one-character tokens are removed, then each token is lemmatized. Stop words are removed *before* lemmatization because the stop-word list contains unmodified words. The rule follows the original script, so results stay comparable: with its parameters and data v1, the chain gives 96.59% for Logistic Regression and 94.97% for Naive Bayes, against references of 96.58% and 94.97%.

The second choice, `letters_only`, also removes digits, so `£35bn` becomes `bn` instead of `35bn`.

The data is split into 1,354 training, 239 validation and 531 test articles. Settings are chosen on validation. The classical models are then refitted on training plus validation data, and the test set gives the final score. The LSTM is not refitted, because it needs the validation set to decide when to stop. The TF-IDF and LSTM vocabularies never see the articles they are evaluated on.

### Two versions of the data

- **`data-v1`** is the original file: 2,225 articles.
- **`data-v2`** removes 101 repeated articles: 99 exact copies and 2 that differ only in spacing.

Repeated articles are a leak: in the v1 split, 34 of the 557 test articles also appear in the training or validation data.

Git stores only a small `.dvc` file containing the data's hash, so changing version takes two commands:

```text
$ git checkout data-v1 && dvc checkout data/raw/bbc-text.csv.dvc
  2225 articles   md5 f9fbdf2d83a17f0e09ddc33c56816ed1
$ git checkout data-v2 && dvc checkout data/raw/bbc-text.csv.dvc
  2124 articles   md5 b4d650461313850a9174855d5d31afac
```

I also deleted the data, the models and the local DVC cache in a test clone. `dvc pull` restored them, and `dvc status` reported everything up to date.

### A single split gave the wrong conclusion

On one split, v2 looked better: Logistic Regression rose from 96.6% to 98.4% test macro F1. But removing rows changes the whole random split, so the two versions were tested on different articles. I repeated the comparison over 10 random splits:

| Test macro F1, mean ± standard deviation | Data v1 | Data v2 |
|---|---|---|
| Logistic Regression, digits kept | 97.88% ± 0.39 | 97.16% ± 0.43 |
| Logistic Regression, letters only | 97.69% ± 0.43 | 97.14% ± 0.51 |
| Naive Bayes, digits kept | 95.27% ± 1.02 | 92.87% ± 1.21 |
| Naive Bayes, letters only | 95.34% ± 1.03 | 92.92% ± 1.24 |

Removing duplicates actually *lowers* the scores, by 0.7 points for Logistic Regression and 2.4 for Naive Bayes. This is what a leak predicts: v1 rewards models for articles they have already seen. **I keep v2 because its measurement is more honest, not because its score is higher.** Removing digits makes no measurable difference, so they are kept.

## 4. The pipeline

The pipeline has five steps. `train` and `evaluate` are written once with `foreach` and expanded for three models, which gives nine stages.

![Output of `dvc dag`. The separate node `data/v1` is a second pointer to the original data, used only for the comparison in chapter 3.](figures/dvc_dag.png)

**`validate` is a gate.** It checks that texts are not empty and that labels belong to the five topics. With an unknown label and an empty text added on purpose, the pipeline stops before preparing any data, and both problems are saved in `reports/validation.json`:

```text
Running stage 'validate':
Validation failed with 2 errors: see reports/validation.json
ERROR: failed to reproduce 'validate': exited with 1
```

### Connecting Hydra and DVC

The files in `conf/` are the only source of parameters. Hydra reads them when a script runs. DVC reads the *same* files, because each stage lists the keys it uses:

```yaml
prepare:
  params:
    - conf/config.yaml: [seed]
    - conf/data/bbc.yaml: [test_size, validation_size, ...]
    - conf/preprocessing/default.yaml:
```

DVC can also compose Hydra configurations itself, writing the result to `params.yaml`. I did not use this: its documentation describes the composition for `dvc exp run`, whereas this chain must be rebuilt with `dvc repro`, and it would add a second, generated copy of the parameters.

The cost is that the lists are maintained by hand. If a script starts reading a new key and nobody adds it to `dvc.yaml`, DVC will not notice when that key changes.

### Proof that only the necessary stages run

After changing only `alpha`, the Naive Bayes smoothing parameter:

```text
$ dvc repro
Stage 'validate' didn't change, skipping
Stage 'prepare' didn't change, skipping
Stage 'features' didn't change, skipping
Stage 'train@logreg' didn't change, skipping
Running stage 'train@naive_bayes'
Stage 'train@lstm' didn't change, skipping
Stage 'evaluate@logreg' didn't change, skipping
Running stage 'evaluate@naive_bayes'
Stage 'evaluate@lstm' didn't change, skipping
```

With no change at all, all nine stages are skipped.

## 5. Experiment tracking and hyperparameter optimisation

### Experiments

Sweeps use Hydra's `--multirun`. Preprocessing and two selected settings were also run with `dvc exp run -S`. Everything can be rerun with `scripts/run_experiments.sh`.

![MLflow runs with their settings, scores and whether the code had uncommitted changes.](figures/mlflow_runs.png)

![DVC experiments compared with the pipeline at that time (`C=2`, `alpha=1`).](figures/dvc_exp.png)

**Selection rule:** take the highest mean validation macro F1; if two settings are within 0.1 points, take the more regularised one. The test score is never used to choose.

| Model | Validation macro F1 by setting | Chosen |
|---|---|---|
| Logistic Regression (10 splits) | C=2: 97.19% · C=8: 97.35% · **C=32: 97.55%** | C=32 |
| Naive Bayes (10 splits) | α=0.01: 97.39% · **α=0.02: 97.38%** · α=0.05: 96.82% · α=0.1: 96.79% · α=1: 93.14% | α=0.02 |
| LSTM (1 split), 64 units | rate 0.001: 93.46% · rate 0.002: 95.64% | |
| LSTM (1 split), 128 units | rate 0.001: 91.64% · **rate 0.002: 96.64%** | 128 units, 0.002 |

Smoothing matters a lot for Naive Bayes: the default `alpha=1` costs more than 4 points. With about 286,000 one- and two-word features, most of them rare, strong smoothing hides the useful ones. For Logistic Regression, the gain from C=2 to C=32 is only 0.4 points, below the standard deviation between splits (about 1.1), and C=32 is the edge of the grid, so the optimum may lie beyond it.

![The repeated-split runs in MLflow. Each run summarises 10 random splits.](figures/mlflow_repeated.png)

### Tracing a run back to its code and data

![The final LSTM run. The tags hold the Git commit, the state of the code and the data hashes.](figures/mlflow_run.png)

For this run (`05b91e11`):

1. `git_commit` is `2c88439` and `git_dirty` is `False`, so `git checkout 2c88439` gives the exact code and configuration.
2. `raw_data_md5` is `b4d65046…`, the hash in that commit's `data/raw/bbc-text.csv.dvc`, which is data v2.
3. `dvc checkout data/raw/bbc-text.csv.dvc` restores that file. `processed_data_md5` can be compared with `dvc.lock` in the same way.

The `git_dirty` tag matters because a commit hash alone can mislead: a run made with uncommitted changes would point to code that did not produce it. Runs started by `dvc exp run -S` show `True` for this reason.

If the MLflow server does not answer, runs are written to a local database instead and the pipeline continues. A related case appears after `dvc pull`: the restored model refers to a run that does not exist on the new machine. `evaluate` then creates a new run and records the original identifier.

![Files stored with a run: the resolved Hydra configuration, the model and the validation figures.](figures/mlflow_artifacts.png)

## 6. Exploitation of the results

### Comparison of the models

| Model | Validation macro F1 | Test macro F1 | Test accuracy | Errors out of 531 | Reference accuracy |
|---|---|---|---|---|---|
| Logistic Regression | 95.18% | **98.41%** | **98.49%** | 8 | 96.58% |
| Naive Bayes | 96.96% | 97.91% | 98.12% | 10 | 94.97% |
| LSTM | 96.64% | 96.57% | 96.80% | 17 | 99.22% |

These scores come from one split, so small gaps should not be over-read. Two errors separate the classical models, and Naive Bayes is ahead on validation. Over 10 splits their mean test macro F1 is 97.60% and 97.53%, which is effectively a tie.

The LSTM makes about twice as many errors as Logistic Regression and takes over a minute to train instead of seconds. A plausible reason is the size of the dataset: 1,354 articles are few for learning word representations from zero, while topic is largely visible from vocabulary alone.

**The LSTM does not reach its reference of 99.22%, and I do not think it should be expected to.** The original script selected its best epoch on the test set, which inflates the score. In addition, its test split has 557 articles, on which 99.22% is impossible: 552 correct gives 99.10% and 553 gives 99.28%. The reference must come from another setup. My network is also smaller (128 units and 400 tokens instead of 300 and 768) to keep training affordable on a CPU.

### Error analysis

<div class="pair">
<figure><img src="../evaluation/logreg/confusion_matrix.png"><figcaption>Logistic Regression, test set</figcaption></figure>
<figure><img src="../evaluation/lstm/confusion_matrix.png"><figcaption>LSTM, test set</figcaption></figure>
</div>

Business is involved in most errors: it is the true or predicted topic in 5 of the 8 Logistic Regression errors and 10 of the 17 LSTM errors. Business articles are often *about* companies in another field.

Four articles are misclassified by all three models, and each belongs to two topics:

| Article | Label | All three predict |
|---|---|---|
| Alastair Campbell advises the Lions rugby tour | sport | politics |
| McDonald's sponsors an MTV show | business | entertainment |
| BBC wins interactive Bafta awards | tech | entertainment |
| Card fraudsters move to the web | business | tech |

These are weaknesses of the task as much as of the models. A single label cannot describe them, so more tuning is unlikely to help. A second label or a confidence threshold with human review would.

![Word clouds of the test articles, grouped by the topic Logistic Regression predicted. Words such as "said" and "will" dominate every topic, which shows why TF-IDF weighting is needed.](../evaluation/logreg/word_clouds.png)

### Limits of the chain: reproducibility had to be earned

Fixing the seed was not enough. The same code, data and seed gave LSTM test accuracies of 91.0% and 93.7%. There were two separate causes:

1. **MLflow's telemetry.** A background thread draws one number from Python's global random generator at an unpredictable moment. If this happens between setting the seed and building the network, all initial weights change. Telemetry is now disabled in the Hydra configuration.
2. **Weight initialisation.** I first believed the problem solved, because two full runs matched. A later rebuild from a clean copy did not. Keras initialises recurrent weights with a QR decomposition whose last digit varied between processes. Only a difference of 0.0000001, but training amplifies it. Another standard initialiser (Glorot) avoids the calculation.

After the second fix, 40 of 40 process starts gave identical weights, 12 of 12 short trainings matched, and all four sweep settings gave identical weights when trained twice. This was verified on one machine only. A different processor may still give slightly different LSTM scores. The tag `baseline-reproducible` predates the second fix, so its LSTM result is not fully reproducible.

The lesson is that two matching runs are weak evidence: the second problem appeared in about 1 short run in 12.

## 7. Critical review

### What would break in production

- **The data is old and closed.** The articles date from the mid-2000s. New names and subjects would be unknown words, and quality would fall without any alert.
- **The validation gate checks form, not meaning.** It catches an unknown label but not a wrong one, a change of language or a shift in topic proportions.
- **There is no "none of these" answer.** An article about health would still receive one of the five topics.
- **Storage is local.** The DVC remote is a folder and MLflow uses a SQLite file with absolute paths. Neither suits a team, and the MLflow history cannot simply be copied to another machine.
- **There is no serving layer.** The chain ends with a stored model. Preprocessing would have to be packaged with it, or training and serving could drift apart.
- **The test set is not fully independent.** Test scores were never used to choose a setting, but the 10 random splits used to tune the classical models draw from all articles, including those in the final test set. The final scores may therefore be slightly optimistic. A sample set aside from the start would be cleaner.

### What I would add next, in order

1. **Continuous integration:** run the tests and a short `dvc repro` on every pull request. A scheduled rebuild that compares results would have found the second reproducibility problem automatically.
2. **Shared storage:** an object store for DVC and a real MLflow server.
3. **A model registry with a promotion rule:** a new model replaces the current one only if it wins over repeated splits, not on a single one.
4. **Monitoring:** track unknown words, predicted topic proportions and confidence, with a sample labelled by people.
5. **Pretrained embeddings** before a larger LSTM, since the lack of data is the likely limit.

### Conclusion

The chain rebuilds from a clean copy, reruns only what changed, and links each result to its code and data. The most useful findings came from distrusting good results: a data version that seemed better was not, and a model that seemed reproducible was not. Both were found because repeating the work had become cheap, which is the main benefit of the chain.

*AI assistance: Claude Code was used to develop the code, run the experiments and draft this report.*
