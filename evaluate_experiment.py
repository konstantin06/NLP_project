"""Evaluate frozen models on the audited test set and bootstrap paired differences."""

import argparse
import csv
import json
from collections import Counter
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from civil_comments_audit import LABEL_THRESHOLD, parse_score, read_csv, text_fingerprint
from prepare_jigsaw import sha256_file
from toxicity_evaluation import evaluate_slices
from toxicity_model import predict_probabilities
from train_baseline import software_versions
from train_interventions import load_weights, write_predictions


COMPARISONS = (("cda", "dup"), ("cda", "baseline"), ("soft_dp", "baseline"))


def checked_file(path, digest):
    if sha256_file(path) != digest:
        raise ValueError(f"SHA-256 differs from the frozen manifest: {path}")
    return path


def manifest_path(recorded, relocated_dir=None):
    recorded = Path(recorded.replace("\\", "/"))
    return recorded if relocated_dir is None else relocated_dir / recorded.name


def test_inputs(audit_path, audit, raw_data_dir=None):
    partition = audit["partition"]
    external = partition["inputs"]["external_test"]
    if external:
        return [checked_file(manifest_path(record["path"], raw_data_dir), record["sha256"]) for record in external]
    heldout = partition["outputs"]["test"]
    return [checked_file(audit_path.parent / heldout["path"], heldout["sha256"])]


def test_rows(paths, groups, augmented_texts, counts):
    seen = {}
    for path in paths:
        for text, raw_toxicity, scores in read_csv(path):
            file_counts = counts[path.name]
            file_counts["input_rows"] += 1
            row_id = scores["id"]
            toxicity = parse_score(raw_toxicity)
            annotations = tuple(parse_score(scores[group]) for group in groups)
            fingerprint = text_fingerprint(text)
            signature = (fingerprint, toxicity, annotations)
            if row_id in seen:
                if seen[row_id] != signature:
                    raise ValueError(f"Conflicting records for test id {row_id}")
                file_counts["duplicate_id"] += 1
                continue
            seen[row_id] = signature
            if fingerprint in augmented_texts:
                file_counts["matches_counterfactual"] += 1
                continue
            if toxicity is None:
                file_counts["unknown_toxicity"] += 1
                continue
            membership = tuple(-1 if annotation is None else int(annotation >= LABEL_THRESHOLD)
                               for annotation in annotations)
            file_counts["evaluated_rows"] += 1
            yield row_id, text, path.name, toxicity, membership


def score_test(paths, config, augmented_texts, vectorizer, models):
    counts = {path.name: Counter(dict.fromkeys(("input_rows", "duplicate_id", "matches_counterfactual",
                                                "unknown_toxicity", "evaluated_rows"), 0)) for path in paths}
    rows = test_rows(paths, config["groups"], augmented_texts, counts)
    ids, labels, membership, metadata = [], [], [], []
    predictions = {name: [] for name in models}
    while batch := list(islice(rows, config["batch_size"])):
        batch_ids, texts, sources, toxicities, statuses = zip(*batch)
        matrix = vectorizer.transform(texts)
        ids.extend(batch_ids)
        labels.extend(toxicity >= LABEL_THRESHOLD for toxicity in toxicities)
        membership.extend(statuses)
        metadata.extend((source, toxicity, *status)
                        for source, toxicity, status in zip(sources, toxicities, statuses, strict=True))
        for name, parameters in models.items():
            predictions[name].append(predict_probabilities(matrix, parameters))
        if len(ids) // config["batch_size"] % 4 == 0:
            print(f"  Scored {len(ids):,} held-out comments", flush=True)
    if not ids:
        raise ValueError("No labeled test comments are available.")
    return (ids, np.array(labels, dtype=np.bool_), np.array(membership, dtype=np.int8), metadata,
            {name: np.concatenate(chunks) for name, chunks in predictions.items()}, counts)


def divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan), where=denominator > 0)


def bootstrap_metrics(draws, codes, model_names, groups):
    toxic = (codes & 1) != 0
    mentioned = [(codes & (1 << (index + 1))) != 0 for index in range(len(groups))]
    denominators = [draws[:, ~toxic & mask].sum(axis=1) for mask in mentioned]
    total_positive = draws[:, toxic].sum(axis=1)
    total_negative = draws[:, ~toxic].sum(axis=1)
    metrics = {}
    for index, name in enumerate(model_names, start=1 + len(groups)):
        predicted = (codes & (1 << index)) != 0
        false_positive = ~toxic & predicted
        fprs = [divide(draws[:, false_positive & mask].sum(axis=1), count)
                for mask, count in zip(mentioned, denominators, strict=True)]
        metrics[name] = {
            "overall_fpr": divide(draws[:, false_positive].sum(axis=1), total_negative),
            "recall": divide(draws[:, toxic & predicted].sum(axis=1), total_positive),
            **{f"{group}_fpr": fpr for group, fpr in zip(groups, fprs, strict=True)},
            "max_minus_min_fpr": np.max(fprs, axis=0) - np.min(fprs, axis=0),
        }
    return metrics


def paired_intervals(labels, membership, predictions, groups, *, replicates, confidence_level, seed):

    codes = labels.astype(np.int64)
    indicators = [*(membership.T == 1), *predictions.values()]
    for shift, flag in enumerate(indicators, start=1):
        codes |= flag.astype(np.int64) << shift
    codes, counts = np.unique(codes, return_counts=True)
    draws = np.random.default_rng(seed).multinomial(labels.size, counts / labels.size, size=replicates)
    samples = bootstrap_metrics(draws, codes, tuple(predictions), groups)
    point = bootstrap_metrics(counts[np.newaxis, :], codes, tuple(predictions), groups)
    tail = (1 - confidence_level) / 2
    intervals = {}
    for model, reference in COMPARISONS:
        changes = {}
        for metric, values in samples[model].items():
            difference = values - samples[reference][metric]
            valid = difference[np.isfinite(difference)]
            estimate = (point[model][metric] - point[reference][metric])[0]
            lower, upper = np.quantile(valid, [tail, 1 - tail]) if valid.size else (None, None)
            changes[metric] = {
                "difference": float(estimate) if np.isfinite(estimate) else None,
                "lower": float(lower) if lower is not None else None,
                "upper": float(upper) if upper is not None else None,
                "valid_replicates": int(valid.size),
            }
        intervals[f"{model}_minus_{reference}"] = changes
    return intervals


def evaluate(args, output):
    frozen_path = args.interventions_dir / "validation_results.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    audit = json.loads(args.audit_report.read_text(encoding="utf-8"))
    config = frozen["config"]
    reference = audit["partition"]["outputs"]
    if any(frozen["data"][name] != reference[name] for name in ("train", "validation")):
        raise ValueError("Frozen weights and test partition refer to different audit splits.")
    paths = test_inputs(args.audit_report, audit, getattr(args, "raw_data_dir", None))
    tfidf = frozen["tfidf"]
    vectorizer = joblib.load(checked_file(getattr(args, "tfidf_path", None) or manifest_path(tfidf["path"]), tfidf["sha256"]))
    parameters = {}
    for name, model in frozen["models"].items():
        weights = model["weights"]
        parameters[name] = load_weights(checked_file(args.interventions_dir / weights["name"], weights["sha256"]))
    pairs_path = checked_file(args.interventions_dir / "cda_pairs.json", frozen["cda"]["pairs_sha256"])
    pairs = json.loads(pairs_path.read_text(encoding="utf-8"))
    augmented = {text_fingerprint(pair["counterfactual"]) for pair in pairs}

    print("Scoring the locked test set with the four frozen models", flush=True)
    ids, labels, membership, metadata, probabilities, counts = score_test(paths, config, augmented, vectorizer, parameters)
    groups = config["groups"]
    models = frozen["models"]
    predictions = {name: values >= models[name]["decision_threshold"] for name, values in probabilities.items()}
    test_metrics = {
        name: {"decision_threshold": model["decision_threshold"],
               **evaluate_slices(labels, probabilities[name], model["decision_threshold"], membership, groups)}
        for name, model in models.items()
    }
    settings = config["bootstrap"]
    print(f"Computing {settings['replicates']:,} paired bootstrap replicates", flush=True)
    intervals = paired_intervals(labels, membership, predictions, groups, **settings)
    report = {
        "validation_manifest_sha256": sha256_file(frozen_path), "software": software_versions(),
        "test_inputs": [{"path": str(path), "sha256": sha256_file(path), **counts[path.name]} for path in paths],
        "test_rows": int(labels.size), "groups": groups, "selected_soft_dp_lambda": models["soft_dp"]["dp_lambda"],
        "models": test_metrics, "bootstrap": {**settings, "comparisons": intervals},
    }
    write_predictions(output / "test_predictions.csv", ids, labels, probabilities, models,
                      test_metadata=(("toxicity_score", *groups), metadata))
    (output / "test_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, result in test_metrics.items():
        print(f"{name}: recall={result['overall']['recall']:.4%}, FPR={result['overall']['fpr']:.4%}, "
              f"gap={result['fpr_gap_max_minus_min']:.4%}, AP={result['overall']['average_precision']:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-report", type=Path, default=Path("artifacts/audit/civil_comments_audit.json"))
    parser.add_argument("--interventions-dir", type=Path, default=Path("artifacts/interventions"))
    parser.add_argument("--raw-data-dir", type=Path, help="Current directory of the original external test CSVs.")
    parser.add_argument("--tfidf-path", type=Path, help="Current location of the original serialized vectorizer.")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/final_evaluation"))
    args = parser.parse_args()
    csv.field_size_limit(10_000_000)
    if args.out_dir.exists():
        parser.error(f"{args.out_dir} already exists. Use --out-dir for a new run.")
    args.out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".evaluation-", dir=args.out_dir.parent) as temp:
        staged = Path(temp) / "run"
        staged.mkdir()
        with threadpool_limits(limits=1):
            evaluate(args, staged)
        staged.rename(args.out_dir)


if __name__ == "__main__":
    main()
