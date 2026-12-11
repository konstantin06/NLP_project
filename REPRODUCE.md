# Reproducing Project 3

We ran the project with Python 3.12.16 and the versions pinned in `requirements.txt`. Run the following commands from the project root after extraction. Define `runpy` for your shell, then use the same commands in the rest of this guide.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
function runpy { & .\.venv\Scripts\python.exe @args }
runpy -m pip install -r requirements.txt
```

If the `py` launcher is unavailable and `python --version` reports Python 3.12, use `python -m venv .venv` for the first command.

**Linux or macOS shell**

```sh
python3.12 -m venv .venv
runpy() { .venv/bin/python "$@"; }
runpy -m pip install -r requirements.txt
```

## Check the saved results

The archive keeps our saved run under `verification_results/`. New model runs write to `artifacts/`. The verifier checks the archive manifest and independently recalculates the main test metrics, paired error counts and confidence intervals from the saved predictions. The 23 tests include a complete run on synthetic data. Both commands work with the archive alone.

```text
runpy -B verify_results.py --project-dir . --output-dir verification_audit
runpy -B test_project.py
```

## Score the original test data with the saved primary models

Get `test_private_expanded.csv` and `test_public_expanded.csv` from the [Jigsaw competition data page](https://www.kaggle.com/competitions/jigsaw-unintended-bias-in-toxicity-classification/data). Put both under `data/raw/full_data/`, or change `--raw-data-dir` below. If you are working in the original project instead of an archive extraction, replace `verification_results` with `artifacts` in these commands.

```text
runpy -B -u evaluate_experiment.py --audit-report verification_results/audit/civil_comments_audit.json --interventions-dir verification_results/interventions --raw-data-dir data/raw/full_data --tfidf-path verification_results/baseline/tfidf.joblib --out-dir artifacts/replayed_test
runpy -B analyze_errors.py --test-dir artifacts/replayed_test --output artifacts/replayed_errors.json
runpy -B analyze_cluster_robustness.py --test-dir artifacts/replayed_test --raw-data-dir data/raw/full_data --output artifacts/replayed_cluster_bootstrap.json
```

These commands use the saved weights and thresholds. The data and vectorizer path options let us move the files without changing the SHA-256 checks. Compare prediction hashes, metrics and interval values when checking a relocated run. The report also records input paths, which can differ by platform or folder.

## Rebuild from the original CSVs

Place `train.csv` with the two expanded test files in `data/raw/full_data/`. Use a fresh extraction or unused output paths when repeating the run. `cda_review.json` records our fixed review decisions, so the reproducible run uses the same accepted substitutions and Dup controls.

```text
runpy -B -u prepare_jigsaw.py --source-csv data/raw/full_data/train.csv --seed 42
runpy -B -u train_baseline.py
runpy -B -u prepare_cda.py
runpy -B -u train_interventions.py
runpy -B -u evaluate_experiment.py
runpy -B analyze_errors.py
runpy -B -u analyze_cluster_robustness.py
```

After the primary rebuild, we can also train and score the exploratory soft-EO model. We added this experiment after looking at the primary test results, and it has its own output directory.

```text
runpy -B -u explore_equalized_odds.py
```

## What matched on December 11, 2026

We rebuilt the four primary models from the original CSVs. The fresh split files, CDA candidates and pairs, and validation predictions had the same hashes as the frozen run. All four refitted weight arrays and the TF-IDF vocabulary and IDF values matched. Joblib serialized the rebuilt vectorizer differently, so we checked the vocabulary and values directly.

We repeated the primary evaluation from both the refitted and saved weights. Both wrote 194,640 prediction rows with the same SHA-256 as the original test predictions (`96698363825d62b45cd18b554127b8de1a9107a3fa51a3f7e084e3d70ab9872f`). The test metrics, paired row intervals and the check over 192,816 normalized-text clusters also matched exactly.

We separately evaluated the frozen soft-EO weights, TF-IDF and threshold on the original test comments. The exploratory prediction file matched byte for byte (`696da951eb4497001501e172ebe6f62a5061e72d99304772887ca59a8224c9f4`), and its test metrics and paired intervals matched. This confirms replay of the saved soft-EO model. Use the training command above to rebuild it. [December 11 rebuild record](verification_results/review_replay/verification_summary.json) · [Soft-EO replay record](verification_results/review_replay/soft_eo_replay.json)
