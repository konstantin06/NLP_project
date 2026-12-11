"""Train CDA, Dup and the validation-selected soft-DP model on the fixed splits."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from civil_comments_audit import text_fingerprint
from prepare_jigsaw import sha256_file
from toxicity_evaluation import choose_recall_threshold, evaluate_slices
from toxicity_model import fit_logistic, predict_probabilities
from train_baseline import audited_split, confirm_label_counts, labeled_batches, membership_label, software_versions


def load_weights(path):
    with np.load(path) as weights:
        return np.append(weights["coef"], weights["intercept"])


def reviewed_pairs(candidates, decisions, train_sha256, config):
    if candidates["train_sha256"] != train_sha256 or candidates["settings"] != config["cda"]:
        raise ValueError("CDA candidates do not match the recorded train split or CDA settings.")
    proposals = {row["id"]: row for row in candidates["candidates"]}
    if set(decisions) != set(proposals):
        raise ValueError("Every candidate must have exactly one recorded CDA review decision.")
    pairs = []
    review_counts = Counter()
    for row_id, candidate in proposals.items():
        decision = decisions[row_id]
        review_counts[decision["reason"]] += 1
        approved = decision["targets"]
        if len(approved) != len(set(approved)) or set(approved) - candidate["variants"].keys():
            raise ValueError(f"Invalid CDA targets for id {row_id}")
        for target in approved:
            pair = {key: candidate[key] for key in ("id", "source_group", "label", "toxicity_score", "original")}
            pairs.append({**pair, "target_group": target, "counterfactual": candidate["variants"][target]})
    return pairs, review_counts


def load_features(path, vectorizer, config, candidate_fingerprints, *, include_ids):
    matrices, labels, membership, ids = [], [], [], []
    collisions = set()
    groups = config["groups"]
    batch_size = config["batch_size"]
    for number, (texts, batch_labels, scores) in enumerate(labeled_batches(path, batch_size), start=1):
        matrices.append(vectorizer.transform(texts))
        labels.append(batch_labels)
        membership.append(np.array([
            [membership_label(row[group]) for group in groups] for row in scores
        ], dtype=np.int8))
        if include_ids:
            ids.extend(row["id"] for row in scores)
        for text in texts:
            fingerprint = text_fingerprint(text)
            if fingerprint in candidate_fingerprints:
                collisions.add(fingerprint)
        if number % 20 == 0:
            print(f"  {path.name}: vectorized {number * batch_size:,} comments", flush=True)
    if not labels:
        raise ValueError(f"{path} has no toxicity labels.")
    return matrices, np.concatenate(labels), np.concatenate(membership), ids, collisions


def validation_result(matrices, parameters, labels, membership, config):
    probabilities = np.concatenate([predict_probabilities(matrix, parameters) for matrix in matrices])
    threshold = choose_recall_threshold(labels, probabilities, config["validation_recall_target"])
    return {"decision_threshold": threshold,
            "validation": evaluate_slices(labels, probabilities, threshold, membership, config["groups"])}, probabilities


def fit_variant(name, matrices, labels, config, dp_lambda=0.0, membership=None):
    iteration = 0

    def progress(_):
        nonlocal iteration
        iteration += 1
        if iteration % 25 == 0:
            print(f"  {name}: {iteration} iterations", flush=True)

    print(f"Training {name} on {labels.size:,} rows", flush=True)
    settings = {**config["logistic"], "dp_lambda": dp_lambda}
    fit = fit_logistic(matrices, labels, group_membership=membership, callback=progress, **settings)
    if not fit.success or not np.isfinite(fit.fun):
        raise RuntimeError(f"{name} optimization failed: {fit.message}")
    print(f"  {name} converged in {fit.nit} iterations", flush=True)
    return fit.x, {"training_rows": int(labels.size), "dp_lambda": dp_lambda, "iterations": int(fit.nit),
                   "objective": float(fit.fun), "message": str(fit.message)}


def store_weights(output, name, parameters):
    path = output / f"{name}_weights.npz"
    np.savez_compressed(path, coef=parameters[:-1], intercept=parameters[-1])
    return {"name": path.name, "sha256": sha256_file(path)}


def write_predictions(path, ids, labels, probabilities, models, test_metadata=()):
    names = tuple(models)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        header = ["id", "label"]
        if test_metadata:
            header += ["source", *test_metadata[0]]
        for name in names:
            header += [f"{name}_p_toxic", f"{name}_prediction"]
        writer.writerow(header)
        for index, (row_id, label) in enumerate(zip(ids, labels, strict=True)):
            record = [row_id, int(label)]
            if test_metadata:
                record.extend(test_metadata[1][index])
            for name in names:
                probability = float(probabilities[name][index])
                record.extend((probability, int(probability >= models[name]["decision_threshold"])))
            writer.writerow(record)


def lambda_selection_key(entry):
    validation = entry["validation"]
    return validation["fpr_gap_max_minus_min"], validation["overall"]["fpr"], entry["dp_lambda"]


def train(args, output):
    config = json.loads(args.config.read_text(encoding="utf-8"))
    audit = json.loads(args.audit_report.read_text(encoding="utf-8"))
    baseline = json.loads((args.baseline_dir / "baseline_metrics.json").read_text(encoding="utf-8"))
    previous_config = baseline["config"]
    if any(config[key] != value for key, value in previous_config.items()):
        raise ValueError("Original experiment settings differ from those used for baseline.")
    if audit["partition"]["seed"] != config["split_seed"]:
        raise ValueError("Experiment split seed differs from the partition seed.")
    reference = audit["partition"]["outputs"]
    if any(baseline["input_splits"][split]["sha256"] != reference[split]["sha256"] for split in ("train", "validation")):
        raise ValueError("Baseline was trained on different data.")
    train_csv = audited_split(args.audit_report, audit, "train")
    val_csv = audited_split(args.audit_report, audit, "validation")
    candidates = json.loads(args.candidates.read_text(encoding="utf-8"))
    decisions = json.loads(args.review.read_text(encoding="utf-8"))
    pairs, review_counts = reviewed_pairs(candidates, decisions, reference["train"]["sha256"], config)
    fingerprints = {text_fingerprint(pair["counterfactual"]) for pair in pairs}

    vectorizer_path = args.baseline_dir / "tfidf.joblib"
    vectorizer = joblib.load(vectorizer_path)
    print("Transforming original train and validation with the baseline TF-IDF", flush=True)
    train_matrices, train_y, train_groups, _, train_matches = load_features(
        train_csv, vectorizer, config, fingerprints, include_ids=False,
    )
    val_matrices, val_y, val_groups, val_ids, val_matches = load_features(
        val_csv, vectorizer, config, fingerprints, include_ids=True,
    )
    confirm_label_counts(audit, "train", train_y)
    confirm_label_counts(audit, "validation", val_y)

    unique_pairs = []
    seen = train_matches | val_matches
    for pair in pairs:
        fingerprint = text_fingerprint(pair["counterfactual"])
        if fingerprint not in seen:
            seen.add(fingerprint)
            unique_pairs.append(pair)
    pair_counts = Counter((pair["source_group"], pair["label"]) for pair in unique_pairs)
    if len(pair_counts) != 2 * len(config["groups"]):
        raise ValueError("CDA review and deduplication must cover both labels in all source groups.")
    print(f"Using {len(unique_pairs)} distinct counterfactuals from "
          f"{len({pair['id'] for pair in unique_pairs})} source IDs", flush=True)

    (output / "cda_pairs.json").write_text(json.dumps(unique_pairs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    models, predictions = {}, {}
    base_parameters = load_weights(args.baseline_dir / "logistic_weights.npz")
    models["baseline"], predictions["baseline"] = validation_result(
        val_matrices, base_parameters, val_y, val_groups, config,
    )
    if models["baseline"] != {key: baseline[key] for key in ("decision_threshold", "validation")}:
        raise ValueError("Baseline predictions do not reproduce the saved validation metrics.")
    models["baseline"]["weights"] = store_weights(output, "baseline", base_parameters)

    augmented_y = np.concatenate([train_y, np.array([pair["label"] for pair in unique_pairs], dtype=np.bool_)])
    for name, field in (("cda", "counterfactual"), ("dup", "original")):
        augmentation = vectorizer.transform([pair[field] for pair in unique_pairs])
        parameters, optimization = fit_variant(name, [*train_matrices, augmentation], augmented_y, config)
        metrics, predictions[name] = validation_result(val_matrices, parameters, val_y, val_groups, config)
        models[name] = {**metrics, **optimization, "weights": store_weights(output, name, parameters)}

    grid = []
    best = None
    for dp_lambda in config["soft_dp_grid"]:
        parameters, optimization = fit_variant(f"soft-DP lambda={dp_lambda:g}", train_matrices, train_y, config,
                                               dp_lambda=dp_lambda, membership=train_groups)
        metrics, probabilities = validation_result(val_matrices, parameters, val_y, val_groups, config)
        entry = {**metrics, **optimization}
        grid.append(entry)
        if best is None or lambda_selection_key(entry) < lambda_selection_key(best):
            best, best_parameters, predictions["soft_dp"] = entry, parameters, probabilities
    models["soft_dp"] = {**best, "weights": store_weights(output, "soft_dp", best_parameters)}

    write_predictions(output / "validation_predictions.csv", val_ids, val_y, predictions, models)
    report = {
        "config": config, "software": software_versions(), "data": reference, "models": models,
        "tfidf": {"path": str(vectorizer_path), "sha256": sha256_file(vectorizer_path)},
        "cda": {
            "candidates": len(decisions), "review_counts": review_counts, "reviewed_pairs": len(pairs),
            "pairs_after_deduplication": len(unique_pairs),
            "distinct_originals": len({pair["id"] for pair in unique_pairs}),
            "by_source_and_label": {f"{source}:{label}": count for (source, label), count in pair_counts.items()},
            "review_sha256": sha256_file(args.review), "pairs_sha256": sha256_file(output / "cda_pairs.json"),
        },
        "soft_dp_grid_results": grid,
    }
    (output / "validation_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Selected soft-DP lambda={best['dp_lambda']:g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, path in {
        "config": "experiment_config.json", "audit-report": "artifacts/audit/civil_comments_audit.json",
        "candidates": "artifacts/cda_candidates.json", "review": "cda_review.json",
        "baseline-dir": "artifacts/baseline", "out-dir": "artifacts/interventions",
    }.items():
        parser.add_argument(f"--{name}", type=Path, default=Path(path))
    args = parser.parse_args()
    csv.field_size_limit(10_000_000)
    if args.out_dir.exists():
        parser.error(f"{args.out_dir} already exists. Use --out-dir for a new run.")
    args.out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".interventions-", dir=args.out_dir.parent) as temp:
        staged = Path(temp) / "run"
        staged.mkdir()
        with threadpool_limits(limits=1):
            train(args, staged)
        staged.rename(args.out_dir)


if __name__ == "__main__":
    main()
