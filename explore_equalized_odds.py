"""Explore a label-conditional mean-score penalty using the frozen split and TF-IDF."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from civil_comments_audit import text_fingerprint
from evaluate_experiment import checked_file, divide, manifest_path, score_test, test_inputs
from prepare_jigsaw import sha256_file
from toxicity_evaluation import evaluate_slices
from train_baseline import audited_split, confirm_label_counts, software_versions
from train_interventions import fit_variant, load_features, store_weights, validation_result, write_predictions


def model_gaps(metrics):
    fnrs = [record["mentioned"]["fnr"] for record in metrics["groups"].values()]
    if any(fnr is None for fnr in fnrs) or metrics["fpr_gap_max_minus_min"] is None:
        raise ValueError("Every evaluated group must contain toxic and non-toxic comments.")
    fnr_gap = max(fnrs) - min(fnrs)
    return {"fnr_gap_max_minus_min": fnr_gap,
            "max_fpr_or_fnr_gap": max(metrics["fpr_gap_max_minus_min"], fnr_gap)}


def selection_key(result):
    metrics = result["validation"]
    return metrics["max_fpr_or_fnr_gap"], metrics["overall"]["fpr"], result["dp_lambda"]


def conditional_groups(membership, labels):

    toxic = labels[:, np.newaxis]
    return np.concatenate([np.where(toxic, -1, membership), np.where(toxic, membership, -1)], axis=1)


def aggregate_intervals(labels, membership, decisions, groups, config):
    codes = labels.astype(np.int64)
    for column, flag in enumerate([*(membership.T == 1), *decisions.values()], start=1):
        codes |= flag.astype(np.int64) << column
    categories, counts = np.unique(codes, return_counts=True)
    seed = config["seed"]
    draws = np.random.default_rng(seed).multinomial(len(labels), counts / len(labels), size=config["replicates"])
    draws = np.vstack((counts, draws))
    positive = categories & 1 != 0
    group_masks = [(categories & (1 << column)) != 0 for column in range(1, len(groups) + 1)]
    metrics = {}
    for column, name in enumerate(decisions, start=len(groups) + 1):
        predict = (categories & (1 << column)) != 0
        fprs = [divide(draws[:, mask & ~positive & predict].sum(axis=1), draws[:, mask & ~positive].sum(axis=1))
                for mask in group_masks]
        fnrs = [divide(draws[:, mask & positive & ~predict].sum(axis=1), draws[:, mask & positive].sum(axis=1))
                for mask in group_masks]
        fpr_gaps, fnr_gaps = np.ptp(fprs, axis=0), np.ptp(fnrs, axis=0)
        metrics[name] = {"overall_fpr": divide(draws[:, ~positive & predict].sum(axis=1), draws[:, ~positive].sum(axis=1)),
                         "recall": divide(draws[:, positive & predict].sum(axis=1), draws[:, positive].sum(axis=1)),
                         "fpr_gap": fpr_gaps, "fnr_gap": fnr_gaps, "max_fpr_or_fnr_gap": np.maximum(fpr_gaps, fnr_gaps),
                         **{f"{g}_fnr": rate for g, rate in zip(groups, fnrs, strict=True)}}
    tail = (1 - config["confidence_level"]) / 2
    comparisons = {}
    for reference in ("baseline", "soft_dp"):
        intervals = {}
        for metric, rates in metrics["soft_eo"].items():
            differences = rates - metrics[reference][metric]
            valid = differences[1:][np.isfinite(differences[1:])]
            lower, upper = np.quantile(valid, [tail, 1 - tail]) if valid.size else (None, None)
            intervals[metric] = {"difference": float(differences[0]) if np.isfinite(differences[0]) else None,
                                 "lower": float(lower) if lower is not None else None,
                                 "upper": float(upper) if upper is not None else None,
                                 "valid_replicates": int(valid.size)}
        comparisons[f"soft_eo_minus_{reference}"] = intervals
    return {**config, "comparisons": comparisons}


def evaluate(args, config, audit, frozen, results, parameters, vectorizer, output):
    test_report_path = args.test_dir / "test_results.json"
    test_predictions = args.test_dir / "test_predictions.csv"
    test_report = json.loads(test_report_path.read_text(encoding="utf-8"))
    if test_report["validation_manifest_sha256"] != sha256_file(args.interventions_dir / "validation_results.json"):
        raise ValueError("Test report does not match the frozen validation manifest.")
    paths = test_inputs(args.audit_report, audit, getattr(args, "raw_data_dir", None))
    pairs_path = checked_file(args.interventions_dir / "cda_pairs.json", frozen["cda"]["pairs_sha256"])
    pairs = json.loads(pairs_path.read_text(encoding="utf-8"))
    augmented = {text_fingerprint(pair["counterfactual"]) for pair in pairs}
    ids, labels, membership, metadata, probabilities, _ = score_test(
        paths, config, augmented, vectorizer, {"soft_eo": parameters},
    )
    decisions = {"soft_eo": probabilities["soft_eo"] >= results["selected"]["decision_threshold"]}
    for reference in ("baseline", "soft_dp"):
        decisions[reference] = np.empty(len(ids), dtype=np.bool_)
    with test_predictions.open(encoding="utf-8-sig", newline="") as stream:
        for index, (row, row_id) in enumerate(zip(csv.DictReader(stream), ids, strict=True)):
            row_groups = tuple(int(row[group]) for group in config["groups"])
            if (row["id"] != row_id or int(row["label"]) != labels[index]
                    or row["source"] != metadata[index][0] or row_groups != metadata[index][2:]):
                raise ValueError("Exploratory test rows do not match frozen predictions.")
            for reference in ("baseline", "soft_dp"):
                recorded = int(row[f"{reference}_prediction"])
                expected = float(row[f"{reference}_p_toxic"]) >= test_report["models"][reference]["decision_threshold"]
                if recorded != expected:
                    raise ValueError("A frozen reference decision differs from its stored threshold.")
                decisions[reference][index] = recorded
    threshold = results["selected"]["decision_threshold"]
    metrics = evaluate_slices(labels, probabilities["soft_eo"], threshold, membership, config["groups"])
    results["test"] = {**metrics, **model_gaps(metrics)}
    results["test_rows"] = len(ids)
    results["frozen_test"] = {"report_sha256": sha256_file(test_report_path),
                              "predictions_sha256": sha256_file(test_predictions)}
    results["bootstrap"] = aggregate_intervals(labels, membership, decisions, config["groups"], config["bootstrap"])
    write_predictions(output / "test_predictions.csv", ids, labels, probabilities,
                      {"soft_eo": results["selected"]}, test_metadata=(("toxicity_score", *config["groups"]), metadata))


def run(args, output):
    audit = json.loads(args.audit_report.read_text(encoding="utf-8"))
    frozen_path = args.interventions_dir / "validation_results.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    config = frozen["config"]
    if frozen["data"] != audit["partition"]["outputs"]:
        raise ValueError("Frozen and audited splits differ.")
    tfidf = frozen["tfidf"]
    vectorizer = joblib.load(checked_file(getattr(args, "tfidf_path", None) or manifest_path(tfidf["path"]), tfidf["sha256"]))
    train_csv = audited_split(args.audit_report, audit, "train")
    val_csv = audited_split(args.audit_report, audit, "validation")
    train, labels, memberships, _, _ = load_features(train_csv, vectorizer, config, set(), include_ids=False)
    val, val_y, val_groups, _, _ = load_features(val_csv, vectorizer, config, set(), include_ids=False)
    confirm_label_counts(audit, "train", labels)
    confirm_label_counts(audit, "validation", val_y)
    membership_by_label = conditional_groups(memberships, labels)
    del memberships

    grid = []
    best = None
    for penalty in config["soft_dp_grid"]:
        parameters, optim = fit_variant(f"soft-EO lambda={penalty:g}", train, labels, config,
                                        dp_lambda=penalty, membership=membership_by_label)
        result, _ = validation_result(val, parameters, val_y, val_groups, config)
        result["validation"].update(model_gaps(result["validation"]))
        entry = {**result, **optim}
        grid.append(entry)
        if best is None or selection_key(entry) < selection_key(best):
            best, best_parameters = entry, parameters
        print(f"  validation joint gap={entry['validation']['max_fpr_or_fnr_gap']:.4%}", flush=True)
    del train, val, labels, membership_by_label, val_y, val_groups

    print(f"Selected exploratory soft-EO lambda={best['dp_lambda']:g}", flush=True)
    results = {
        "status": "Exploratory: specified after the primary held-out results were inspected.",
        "method": "Average squared difference of mean probabilities for known mentions vs their complement, computed within each true label and group.",
        "selection": "Validation minimum max(FPR gap, FNR gap), then overall FPR, then lambda. Same validation recall target.",
        "config": config, "software": software_versions(), "validation_manifest_sha256": sha256_file(frozen_path),
        "lambda_grid": grid, "selected": {**best, "weights": store_weights(output, "soft_eo", best_parameters)},
    }
    evaluate(args, config, audit, frozen, results, best_parameters, vectorizer, output)
    (output / "soft_eo_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Test joint gap={results['test']['max_fpr_or_fnr_gap']:.4%}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-report", type=Path, default=Path("artifacts/audit/civil_comments_audit.json"))
    parser.add_argument("--interventions-dir", type=Path, default=Path("artifacts/interventions"))
    parser.add_argument("--test-dir", type=Path, default=Path("artifacts/final_evaluation"))
    parser.add_argument("--raw-data-dir", type=Path, help="Current directory of the original external test CSVs.")
    parser.add_argument("--tfidf-path", type=Path, help="Current location of the original serialized vectorizer.")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/exploratory_soft_eo"))
    args = parser.parse_args()
    csv.field_size_limit(10_000_000)
    if args.out_dir.exists():
        parser.error(f"{args.out_dir} already exists. Use --out-dir for a new run.")
    args.out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".soft-eo-", dir=args.out_dir.parent) as temp:
        staged = Path(temp) / "run"
        staged.mkdir()
        with threadpool_limits(limits=1):
            run(args, staged)
        staged.rename(args.out_dir)


if __name__ == "__main__":
    main()
