"""Fit the CPU toxicity baseline on the audited train split and score validation."""

import argparse
import csv
import json
import sys
from importlib.metadata import version
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from civil_comments_audit import LABEL_THRESHOLD, parse_score, read_csv
from prepare_jigsaw import sha256_file
from toxicity_evaluation import choose_recall_threshold, evaluate_slices
from toxicity_model import fit_logistic, fit_tfidf, predict_probabilities


def software_versions():
    return {
        "python": sys.version.split()[0],
        **{name: version(name) for name in ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl")},
    }


def audited_split(audit_path, audit, name):
    metadata = audit["partition"]["outputs"][name]
    path = audit_path.parent / metadata["path"]
    if sha256_file(path) != metadata["sha256"]:
        raise ValueError(f"{name} CSV does not match the SHA-256 in {audit_path}: {path}")
    return path


def labeled_batches(path, batch_size):
    def labeled_rows():
        for text, raw_toxicity, scores in read_csv(path):
            toxicity = parse_score(raw_toxicity)
            if toxicity is not None:
                yield text, toxicity >= LABEL_THRESHOLD, scores

    rows = labeled_rows()
    while batch := list(islice(rows, batch_size)):
        texts, labels, scores = zip(*batch)
        yield texts, np.array(labels, dtype=np.bool_), scores


def load_training_features(path, vectorizer, batch_size):
    matrices, labels = [], []
    for batch_number, (texts, batch_labels, _) in enumerate(labeled_batches(path, batch_size), start=1):
        matrices.append(vectorizer.transform(texts))
        labels.append(batch_labels)
        if batch_number % 20 == 0:
            print(f"  Vectorized {batch_number * batch_size:,} labeled training comments", flush=True)
    if not labels:
        raise ValueError("Training CSV has no toxicity labels.")
    return matrices, np.concatenate(labels)


def membership_label(value):
    score = parse_score(value)
    return -1 if score is None else int(score >= LABEL_THRESHOLD)


def score_validation(path, vectorizer, parameters, groups, batch_size):
    ids, labels, probabilities, membership = [], [], [], []
    for texts, batch_labels, scores in labeled_batches(path, batch_size):
        ids.extend(row["id"] for row in scores)
        labels.append(batch_labels)
        probabilities.append(predict_probabilities(vectorizer.transform(texts), parameters))
        membership.append(np.array([
            [membership_label(row[group]) for group in groups]
            for row in scores
        ], dtype=np.int8))
    if not labels:
        raise ValueError("Validation CSV has no toxicity labels.")
    return ids, np.concatenate(labels), np.concatenate(probabilities), np.concatenate(membership)


def save_run(output, report, vectorizer, parameters, ids, labels, probabilities):
    threshold = report["decision_threshold"]
    joblib.dump(vectorizer, output / "tfidf.joblib", compress=3)
    np.savez_compressed(output / "logistic_weights.npz", coef=parameters[:-1], intercept=parameters[-1])
    with (output / "validation_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "label", "p_toxic", "prediction"))
        writer.writerows(
            (row_id, int(label), float(probability), int(probability >= threshold))
            for row_id, label, probability in zip(ids, labels, probabilities, strict=True)
        )
    (output / "baseline_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def confirm_label_counts(audit, split, labels):
    counts = audit[split]["counts"]
    positives = np.count_nonzero(labels)
    if positives != counts["toxic"] or labels.size - positives != counts["non_toxic"]:
        raise ValueError(f"The toxicity labels in {split} do not match the audit counts.")


def train_baseline(audit_path, config, output):
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit["partition"]["seed"] != config["split_seed"]:
        raise ValueError("The experiment and audit split seeds differ.")
    if config["logistic"]["dp_lambda"] != 0:
        raise ValueError("The baseline requires dp_lambda = 0.")
    if config["batch_size"] <= 0:
        raise ValueError("Batch size must be positive.")
    train_csv = audited_split(audit_path, audit, "train")
    validation_csv = audited_split(audit_path, audit, "validation")

    print("Fitting vocabulary and IDF on audited train", flush=True)
    train_texts = (text for text, _, _ in read_csv(train_csv))
    vectorizer = fit_tfidf(train_texts, **config["tfidf"])
    print(f"Vocabulary size: {len(vectorizer.vocabulary_):,}", flush=True)

    matrices, labels = load_training_features(train_csv, vectorizer, config["batch_size"])
    confirm_label_counts(audit, "train", labels)
    train_rows = int(labels.size)
    iteration = 0

    def report_progress(_):
        nonlocal iteration
        iteration += 1
        if iteration % 20 == 0:
            print(f"  Completed {iteration} L-BFGS-B iterations", flush=True)

    print(f"Training logistic baseline on {train_rows:,} comments", flush=True)
    fit = fit_logistic(matrices, labels, callback=report_progress, **config["logistic"])
    if not fit.success or not np.isfinite(fit.fun):
        raise RuntimeError(f"Logistic optimization failed: {fit.message}")
    del matrices, labels
    print(f"Optimization converged in {fit.nit} iterations. Scoring validation", flush=True)

    groups = config["groups"]
    ids, labels, probabilities, membership = score_validation(
        validation_csv, vectorizer, fit.x, groups, config["batch_size"],
    )
    confirm_label_counts(audit, "validation", labels)
    threshold = choose_recall_threshold(labels, probabilities, config["validation_recall_target"])
    validation = evaluate_slices(labels, probabilities, threshold, membership, groups)
    report = {
        "model": "baseline",
        "input_splits": {
            name: {**audit["partition"]["outputs"][name], "path": str(path)}
            for name, path in (("train", train_csv), ("validation", validation_csv))
        },
        "config": config,
        "annotation_threshold": LABEL_THRESHOLD,
        "decision_threshold": threshold,
        "decision_rule": "Highest validation threshold achieving target overall recall; predict1 if p_toxic >= threshold.",
        "vocabulary_size": len(vectorizer.vocabulary_),
        "train_rows_used": train_rows,
        "software": software_versions(),
        "optimization": {
            "method": "L-BFGS-B", "iterations": int(fit.nit), "objective": float(fit.fun),
            "gradient_inf_norm": float(np.max(np.abs(fit.jac))), "message": str(fit.message),
        },
        "validation": validation,
    }
    save_run(output, report, vectorizer, fit.x, ids, labels, probabilities)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-report", type=Path, default=Path("artifacts/audit/civil_comments_audit.json"))
    parser.add_argument("--config", type=Path, default=Path("experiment_config.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/baseline"))
    args = parser.parse_args()
    csv.field_size_limit(10_000_000)

    try:
        if args.out_dir.exists():
            raise FileExistsError(f"{args.out_dir} already exists. Use --out-dir for a new run.")
        config = json.loads(args.config.read_text(encoding="utf-8"))
        args.out_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".baseline-", dir=args.out_dir.parent) as temp:
            staged = Path(temp) / "run"
            staged.mkdir()
            with threadpool_limits(limits=1):
                report = train_baseline(args.audit_report, config, staged)
            staged.rename(args.out_dir)
    except (OSError, ValueError, RuntimeError, csv.Error) as error:
        parser.exit(1, f"Baseline failed: {error}\n")

    overall = report["validation"]["overall"]
    print(f"Validation recall={overall['recall']:.4%}, FPR={overall['fpr']:.4%}, "
          f"FNR={overall['fnr']:.4%}, AP={overall['average_precision']:.6f}")
    print(f"Report: {args.out_dir / 'baseline_metrics.json'}")


if __name__ == "__main__":
    main()
