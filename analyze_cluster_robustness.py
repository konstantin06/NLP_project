"""Estimate paired test error changes under normalized-text cluster resampling."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from analyze_errors import COMPARISONS, load_predictions
from civil_comments_audit import NORMALIZATION, read_csv, text_fingerprint
from evaluate_experiment import checked_file, manifest_path
from prepare_jigsaw import sha256_file


def text_clusters(predictions_path, test_inputs, labels, sources, raw_data_dir=None):
    with predictions_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = {(row["source"], row["id"]): index for index, row in enumerate(csv.DictReader(stream))}
    clusters = np.full(labels.size, -1, dtype=np.int64)
    fingerprints = {}
    for record in test_inputs:
        path = checked_file(manifest_path(record["path"], raw_data_dir), record["sha256"])
        for text, _, raw in read_csv(path):
            index = rows.pop((path.name, raw["id"]), None)
            if index is None:
                continue
            fingerprint = text_fingerprint(text)
            clusters[index] = fingerprints.setdefault(fingerprint, len(fingerprints))
    if rows or np.any(clusters == -1):
        raise ValueError("Some predictions could not be matched to frozen test texts.")

    sizes = np.bincount(clusters)
    first_source = np.full(sizes.size, int(sources.max()) + 1)
    last_source = np.full(sizes.size, -1)
    np.minimum.at(first_source, clusters, sources)
    np.maximum.at(last_source, clusters, sources)
    diagnostics = {
        "comments": int(labels.size),
        "clusters": int(sizes.size),
        "clusters_with_duplicates": int(np.count_nonzero(sizes > 1)),
        "comments_in_clusters_with_duplicates": int(sizes[sizes > 1].sum()),
        "duplicates_beyond_first_comment": int(labels.size - sizes.size),
        "largest_cluster": int(sizes.max()),
        "clusters_spanning_test_sources": int(np.count_nonzero(first_source != last_source)),
    }
    return clusters, diagnostics


def cluster_error_counts(labels, membership, predictions, groups, clusters):
    total = int(clusters.max()) + 1
    scopes = {"overall": np.ones(labels.size, dtype=np.bool_)}
    scopes.update({group: membership[:, index] == 1 for index, group in enumerate(groups)})
    metrics, per_metric = [], []
    for scope, included in scopes.items():
        for error, eligible in (("fpr", included & ~labels), ("fnr", included & labels)):
            metrics.append(f"{scope}_{error}")
            columns = [np.bincount(clusters[eligible], minlength=total)]
            for decision in predictions.values():
                selected_errors = decision if error == "fpr" else ~decision
                columns.append(np.bincount(clusters[eligible & selected_errors], minlength=total))
            per_metric.append(np.column_stack(columns))
    return metrics, np.concatenate(per_metric, axis=1)


def error_rates(totals, metrics, model_names, groups):
    totals = totals.reshape(-1, len(metrics), 1 + len(model_names))
    support = totals[:, :, 0, np.newaxis]
    errors = totals[:, :, 1:]
    values = np.divide(errors, support, out=np.full(errors.shape, np.nan), where=support > 0)
    rates = {}
    for index, name in enumerate(model_names):
        model = {metric: values[:, column, index] for column, metric in enumerate(metrics)}
        for error in ("fpr", "fnr"):
            per_group = np.stack([model[f"{group}_{error}"] for group in groups], axis=1)
            model[f"{error}_gap_max_minus_min"] = np.ptp(per_group, axis=1)
        rates[name] = model
    return rates


def cluster_intervals(counts, metrics, model_names, groups, *, replicates, confidence_level, seed):

    signatures, frequencies = np.unique(counts, return_counts=True, axis=0)
    clusters = counts.shape[0]
    draws = np.random.default_rng(seed).multinomial(clusters, frequencies / clusters, size=replicates)
    samples = error_rates(draws @ signatures, metrics, model_names, groups)
    point = error_rates(frequencies[np.newaxis, :] @ signatures, metrics, model_names, groups)
    tail = (1 - confidence_level) / 2
    intervals = {}
    for model, reference in COMPARISONS:
        changes = {}
        for metric, rates in samples[model].items():
            difference = rates - samples[reference][metric]
            finite = difference[np.isfinite(difference)]
            bounds = [float(bound) for bound in np.quantile(finite, [tail, 1 - tail])] if finite.size else [None, None]
            estimate = (point[model][metric] - point[reference][metric])[0]
            changes[metric] = {
                "difference": float(estimate) if np.isfinite(estimate) else None,
                "lower": bounds[0], "upper": bounds[1], "valid_replicates": int(finite.size),
            }
        intervals[f"{model}_minus_{reference}"] = changes
    return point, intervals, int(frequencies.size)


def verify_point_estimates(point, test_report):
    for name, result in test_report["models"].items():
        expected = {f"overall_{error}": result["overall"][error] for error in ("fpr", "fnr")}
        for group, group_result in result["groups"].items():
            expected.update({f"{group}_{error}": group_result["mentioned"][error] for error in ("fpr", "fnr")})
        expected["fpr_gap_max_minus_min"] = result["fpr_gap_max_minus_min"]
        for key, value in expected.items():
            observed = point[name][key][0]
            if (value is None and np.isfinite(observed)) or (value is not None and not np.isclose(observed, value)):
                raise ValueError(f"Cluster point estimate disagrees with frozen {name}/{key}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", type=Path, default=Path("artifacts/final_evaluation"))
    parser.add_argument("--raw-data-dir", type=Path, help="Current directory of the original test CSVs.")
    parser.add_argument("--output", type=Path, default=Path("artifacts/robustness/cluster_bootstrap.json"))
    args = parser.parse_args()
    csv.field_size_limit(10_000_000)
    predictions_path = args.test_dir / "test_predictions.csv"
    results_path = args.test_dir / "test_results.json"
    test_report = json.loads(results_path.read_text(encoding="utf-8"))
    labels, membership, predictions, sources, _ = load_predictions(predictions_path, test_report)
    clusters, diagnostics = text_clusters(predictions_path, test_report["test_inputs"], labels, sources, args.raw_data_dir)
    groups = test_report["groups"]
    metrics, counts = cluster_error_counts(labels, membership, predictions, groups, clusters)
    settings = {key: test_report["bootstrap"][key] for key in ("replicates", "confidence_level", "seed")}
    point, intervals, signatures = cluster_intervals(counts, metrics, tuple(predictions), groups, **settings)
    verify_point_estimates(point, test_report)
    report = {
        "analysis": "Exploratory paired cluster bootstrap with the original frozen thresholds and test rows.",
        "inputs": [{"path": str(path), "sha256": sha256_file(path)} for path in (results_path, predictions_path)],
        "test_inputs": test_report["test_inputs"],
        "groups": groups,
        "normalization": NORMALIZATION,
        "resampling": "Normalized-text clusters are sampled with replacement across the pooled test set. "
        "All rows in a drawn cluster enter together, with identical draws for all models and metrics.",
        "cluster_diagnostics": {**diagnostics, "distinct_cluster_count_vectors": signatures},
        "bootstrap": {**settings, "comparisons": intervals},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(f"Resampled {diagnostics['clusters']:,} normalized-text clusters from {labels.size:,} test rows.")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
