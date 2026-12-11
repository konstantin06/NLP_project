"""Count paired test errors repaired or introduced by each intervention."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from civil_comments_audit import LABEL_THRESHOLD
from prepare_jigsaw import sha256_file


COMPARISONS = (("cda", "baseline"), ("dup", "baseline"), ("soft_dp", "baseline"), ("cda", "dup"))


def load_predictions(path, test_report):
    groups = test_report["groups"]
    models = test_report["models"]
    expected_rows = test_report["test_rows"]
    labels = np.empty(expected_rows, dtype=np.bool_)
    membership = np.empty((expected_rows, len(groups)), dtype=np.int8)
    predictions = {name: np.empty(expected_rows, dtype=np.bool_) for name in models}
    expected_sources = {
        Path(record["path"].replace("\\", "/")).name: record["evaluated_rows"]
        for record in test_report["test_inputs"]
    }
    source_indices = {name: index for index, name in enumerate(expected_sources)}
    sources = np.empty(expected_rows, dtype=np.int32)
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        required = {"id", "label", "source", "toxicity_score", *groups}
        for name in models:
            required.update((f"{name}_p_toxic", f"{name}_prediction"))
        missing = required - set(rows.fieldnames or ())
        if missing:
            raise ValueError(f"Missing prediction CSV columns: {', '.join(sorted(missing))}")
        for index, row in enumerate(rows):
            row_id = row["id"]
            if not row_id or row_id in seen or index >= expected_rows:
                raise ValueError(f"Unexpected or duplicate prediction row: {row_id}")
            seen.add(row_id)
            if row["source"] not in source_indices:
                raise ValueError(f"Unexpected test source for id {row_id}: {row['source']}")
            sources[index] = source_indices[row["source"]]
            label = int(row["label"])
            toxicity = float(row["toxicity_score"])
            if not 0 <= toxicity <= 1 or label != int(toxicity >= LABEL_THRESHOLD):
                raise ValueError(f"Label differs from the toxicity annotation for id {row_id}")
            labels[index] = label
            statuses = [int(row[group]) for group in groups]
            if any(status not in (-1, 0, 1) for status in statuses):
                raise ValueError(f"Invalid group membership for id {row_id}")
            membership[index] = statuses
            for name, result in models.items():
                probability = float(row[f"{name}_p_toxic"])
                predicted = int(row[f"{name}_prediction"])
                if not 0 <= probability <= 1 or predicted != int(probability >= result["decision_threshold"]):
                    raise ValueError(f"Decision differs from the {name} probability or threshold for id {row_id}")
                predictions[name][index] = predicted
    if len(seen) != expected_rows:
        raise ValueError(f"Expected {expected_rows} prediction rows, found {len(seen)}.")
    observed_counts = np.bincount(sources, minlength=len(source_indices))
    if not np.array_equal(observed_counts, list(expected_sources.values())):
        raise ValueError("Per-source prediction counts differ from the test report.")
    return labels, membership, predictions, sources, source_indices


def paired_errors(labels, reference, model):
    fp_before = reference & ~labels
    fn_before = ~reference & labels
    fp_after = model & ~labels
    fn_after = ~model & labels
    return {
        "rows": int(labels.size),
        "toxic": int(labels.sum()),
        "non_toxic": int((~labels).sum()),
        "reference_fp": int(fp_before.sum()),
        "model_fp": int(fp_after.sum()),
        "corrected_fp": int((fp_before & ~fp_after).sum()),
        "new_fp": int((~fp_before & fp_after).sum()),
        "reference_fn": int(fn_before.sum()),
        "model_fn": int(fn_after.sum()),
        "corrected_fn": int((fn_before & ~fn_after).sum()),
        "new_fn": int((~fn_before & fn_after).sum()),
    }


def verify_counts(counts, reference, model):
    for metric in ("rows", "toxic", "non_toxic"):
        if counts[metric] != reference[metric] or counts[metric] != model[metric]:
            raise ValueError(f"Paired sample {metric} differs from the test report.")
    for error in ("fp", "fn"):
        reference_total, model_total = reference[error], model[error]
        if (counts[f"reference_{error}"] != reference_total
                or counts[f"model_{error}"] != model_total
                or counts[f"new_{error}"] - counts[f"corrected_{error}"] != model_total - reference_total):
            raise ValueError(f"Paired {error} transitions differ from the test report.")


def analyze(test_report, labels, membership, predictions):
    results = {}
    for model, reference in COMPARISONS:
        before, after = predictions[reference], predictions[model]
        reference_report = test_report["models"][reference]
        model_report = test_report["models"][model]
        overall = paired_errors(labels, before, after)
        verify_counts(overall, reference_report["overall"], model_report["overall"])
        groups = {}
        for index, group in enumerate(test_report["groups"]):
            statuses = membership[:, index]
            group_counts = {}
            for status, name in ((1, "mentioned"), (0, "known_complement"), (-1, "unknown")):
                mask = statuses == status
                counts = paired_errors(labels[mask], before[mask], after[mask])
                if status >= 0:
                    verify_counts(counts, reference_report["groups"][group][name], model_report["groups"][group][name])
                elif counts["rows"] != model_report["groups"][group]["unknown_identity_rows"]:
                    raise ValueError(f"Unknown membership count differs from the test report for {group}.")
                group_counts[name] = counts
            groups[group] = group_counts
        results[f"{model}_minus_{reference}"] = {
            "model": model, "reference": reference, "overall": overall, "groups": groups,
        }
    return results


def fpr_by_source(groups, labels, membership, predictions, sources, source_indices):
    result = {}
    for source, index in source_indices.items():
        is_source = sources == index
        models = {}
        for model, decision in predictions.items():
            slices = {}
            for group_index, group in enumerate(groups):
                negative = is_source & ~labels & (membership[:, group_index] == 1)
                denominator = int(negative.sum())
                false_positive = int((negative & decision).sum())
                slices[group] = {"non_toxic": denominator, "fp": false_positive,
                                 "fpr": false_positive / denominator if denominator else None}
            rates = [row["fpr"] for row in slices.values()]
            gap = max(rates) - min(rates) if all(rate is not None for rate in rates) else None
            models[model] = {"fpr_gap_max_minus_min": gap, "groups": slices}
        result[source] = {"rows": int(is_source.sum()), "models": models}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", type=Path, default=Path("artifacts/final_evaluation"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/error_analysis/error_analysis.json"))
    args = parser.parse_args()
    predictions_path = args.test_dir / "test_predictions.csv"
    report_path = args.test_dir / "test_results.json"
    test_report = json.loads(report_path.read_text(encoding="utf-8"))
    labels, membership, predictions, sources, source_indices = load_predictions(predictions_path, test_report)
    comparisons = analyze(test_report, labels, membership, predictions)
    report = {
        "inputs": [{"path": str(path), "sha256": sha256_file(path)} for path in (report_path, predictions_path)],
        "definitions": {
            "corrected_fp": "Non-toxic comment misclassified by the reference and classified correctly by the model.",
            "new_fp": "Non-toxic comment classified correctly by the reference and misclassified by the model.",
            "corrected_fn": "Toxic comment misclassified by the reference and classified correctly by the model.",
            "new_fn": "Toxic comment classified correctly by the reference and misclassified by the model.",
        },
        "test_rows": int(labels.size),
        "all_selected_groups_unknown": int(np.count_nonzero(np.all(membership == -1, axis=1))),
        "comparisons": comparisons,
        "fpr_by_test_source": fpr_by_source(test_report["groups"], labels, membership, predictions,
                                            sources, source_indices),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    for name, comparison in comparisons.items():
        counts = comparison["overall"]
        print(f"{name}: corrected FP={counts['corrected_fp']}, new FP={counts['new_fp']}, "
              f"corrected FN={counts['corrected_fn']}, new FN={counts['new_fn']}")
    print(f"Verified against frozen test metrics. Report at {args.output}")


if __name__ == "__main__":
    main()
