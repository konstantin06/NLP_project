"""Independently audit the saved Project 3 results, without loading model pickles.

Usage: python verify_results.py --project-dir . --output-dir verification_audit

Requires only Python and NumPy. It does not import any original project module.
It verifies every saved prediction, independently recomputes all primary metrics
and paired row bootstrap intervals, and checks saved hashes and cross-file links.
Training, inference from raw text and text-cluster intervals require raw CSVs and
are explicitly outside this prediction-only audit.
"""

import argparse
import csv
import hashlib
import json
import math
import platform
from collections import Counter
from itertools import combinations
from pathlib import Path, PurePosixPath

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_ratio(a, b):
    return float(a / b) if b else None


def average_precision(y, score):
    """Stepwise precision-recall area, grouping tied scores before integration."""
    if not y.sum():
        return None
    order = np.argsort(-score, kind="stable")
    ranked = y[order].astype(np.int64)
    scores = score[order]
    last = np.r_[np.flatnonzero(scores[1:] != scores[:-1]), len(scores) - 1]
    positives = np.cumsum(ranked)[last]
    increments = np.diff(np.r_[0, positives])
    precision = positives / (last + 1)
    return float(np.sum(increments * precision) / positives[-1])


def roc_auc(y, score):
    """Mann-Whitney probability with half credit for positive-negative ties."""
    positive = int(y.sum())
    negative = int(len(y) - positive)
    if not positive or not negative:
        return None
    order = np.argsort(score, kind="stable")
    scores = score[order]
    labels = y[order]
    starts = np.r_[0, np.flatnonzero(scores[1:] != scores[:-1]) + 1]
    lengths = np.diff(np.r_[starts, len(y)])
    positives = np.add.reduceat(labels.astype(np.int64), starts)
    average_ranks = starts + (lengths + 1) / 2
    rank_sum = float(np.sum(positives * average_ranks))
    return (rank_sum - positive * (positive + 1) / 2) / (positive * negative)


def evaluate(y, score, threshold):
    d = score >= threshold
    tp, fp = int(np.sum(d & y)), int(np.sum(d & ~y))
    tn, fn = int(np.sum(~d & ~y)), int(np.sum(~d & y))
    return {
        "rows": len(y), "toxic": tp + fn, "non_toxic": fp + tn,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "recall": safe_ratio(tp, tp + fn), "fpr": safe_ratio(fp, fp + tn),
        "fnr": safe_ratio(fn, tp + fn), "average_precision": average_precision(y, score),
    }


def extended(y, score, threshold):
    m = evaluate(y, score, threshold)
    precision = safe_ratio(m["tp"], m["tp"] + m["fp"])
    m.update({
        "accuracy": safe_ratio(m["tp"] + m["tn"], len(y)),
        "precision": precision,
        "f1": safe_ratio(2 * m["tp"], 2 * m["tp"] + m["fp"] + m["fn"]),
        "balanced_accuracy": (m["recall"] + 1 - m["fpr"]) / 2
                             if m["recall"] is not None and m["fpr"] is not None else None,
        "roc_auc": roc_auc(y, score),
        "selection_rate": float(np.mean(score >= threshold)) if len(y) else None,
        "mean_probability": float(np.mean(score)) if len(y) else None,
        "label_prevalence": float(np.mean(y)) if len(y) else None,
    })
    return m


def transitions(y, before, after):
    return {
        "rows": len(y), "toxic": int(y.sum()), "non_toxic": int((~y).sum()),
        "reference_fp": int(np.sum(~y & before)), "model_fp": int(np.sum(~y & after)),
        "corrected_fp": int(np.sum(~y & before & ~after)),
        "new_fp": int(np.sum(~y & ~before & after)),
        "reference_fn": int(np.sum(y & ~before)), "model_fn": int(np.sum(y & ~after)),
        "corrected_fn": int(np.sum(y & ~before & after)),
        "new_fn": int(np.sum(y & before & ~after)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("verification_audit"))
    args = parser.parse_args()
    root = args.project_dir.resolve()
    vr = root / "verification_results"
    if not vr.is_dir():
        vr = root / "artifacts"
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)



    frozen_directories = ("audit", "baseline", "interventions", "final_evaluation",
                          "error_analysis", "robustness", "exploratory_soft_eo")
    json_files = [path for name in frozen_directories for path in (vr / name).glob("*.json")]
    if (vr / "cda_candidates.json").is_file():
        json_files.append(vr / "cda_candidates.json")
    reports = {f"verification_results/{path.relative_to(vr).as_posix()}": json.loads(path.read_text(encoding="utf-8-sig"))
               for path in sorted(json_files) if out not in path.parents}
    for name in ("experiment_config.json", "cda_review.json"):
        path = root / name
        if path.is_file():
            reports[name] = json.loads(path.read_text(encoding="utf-8-sig"))
    final = reports["verification_results/final_evaluation/test_results.json"]
    frozen = reports["verification_results/interventions/validation_results.json"]
    baseline = reports["verification_results/baseline/baseline_metrics.json"]
    groups, models = final["groups"], list(final["models"])
    failed = []
    checked = Counter()

    def check(condition, location, observed=None, expected=None):
        checked[location.split("/")[0]] += 1
        if not bool(condition):
            failed.append({"location": location, "observed": observed, "expected": expected})

    def same(expected, observed, location):
        if isinstance(expected, dict):
            for k, v in expected.items():
                check(k in observed, location + "/key:" + k, None, "present")
                if k in observed:
                    same(v, observed[k], location + "/" + k)
        elif isinstance(expected, list):
            check(len(expected) == len(observed), location + "/length", len(observed), len(expected))
            for i, (a, b) in enumerate(zip(expected, observed)):
                same(a, b, location + f"/{i}")
        elif isinstance(expected, (float, int)) and not isinstance(expected, bool):
            check(observed is not None and math.isclose(expected, observed, rel_tol=1e-11, abs_tol=1e-12),
                  location, observed, expected)
        else:
            check(expected == observed, location, observed, expected)



    manifest = root / "MANIFEST.sha256"
    verified_hashes = []
    if manifest.exists():
        for line in manifest.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            digest, name = line.split(maxsplit=1)
            name = name.lstrip("*").replace("\\", "/")
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or any(":" in part for part in relative.parts):
                raise ValueError(f"Manifest member is outside the package: {name}")
            path = (root / relative).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"Manifest member resolves outside the package: {name}")
            check(path.is_file(), "manifest/" + name + "/exists")
            if path.is_file():
                actual = sha256(path)
                check(digest == actual, "manifest/" + name, actual, digest)
                verified_hashes.append(name)
    check(sha256(vr / "interventions/validation_results.json") == final["validation_manifest_sha256"],
          "cross_file/final_validation_hash")
    for model, result in frozen["models"].items():
        check(sha256(vr / "interventions" / result["weights"]["name"]) == result["weights"]["sha256"],
              "cross_file/weights/" + model)
        same(result["decision_threshold"], final["models"][model]["decision_threshold"],
             "cross_file/threshold/" + model)
    check(sha256(vr / "baseline/tfidf.joblib") == frozen["tfidf"]["sha256"], "cross_file/tfidf_hash")
    check(sha256(root / "cda_review.json") == frozen["cda"]["review_sha256"], "cross_file/cda_review_hash")
    check(sha256(vr / "interventions/cda_pairs.json") == frozen["cda"]["pairs_sha256"], "cross_file/cda_pairs_hash")
    same(baseline["validation"], frozen["models"]["baseline"]["validation"], "cross_file/baseline_validation")
    audit = reports["verification_results/audit/civil_comments_audit.json"]
    same(audit["partition"]["outputs"], frozen["data"], "cross_file/split_metadata")
    for name in ("train", "validation"):
        same(audit[name]["counts"]["rows"], frozen["data"][name]["rows"], "cross_file/split_rows/" + name)

    csv_path = vr / "final_evaluation/test_predictions.csv"
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    n = len(rows)
    ids = np.array([r["id"] for r in rows])
    sources = np.array([r["source"] for r in rows])
    label_values = np.array([int(r["label"]) for r in rows])
    y = label_values.astype(bool)
    toxicity = np.array([float(r["toxicity_score"]) for r in rows])
    status = np.array([[int(r[g]) for g in groups] for r in rows], dtype=np.int8)
    scores = {m: np.array([float(r[m + "_p_toxic"]) for r in rows]) for m in models}
    decisions = {m: np.array([int(r[m + "_prediction"]) for r in rows]) for m in models}
    id_index = {str(row_id): i for i, row_id in enumerate(ids)}
    check(n == final["test_rows"], "rows/total", n, final["test_rows"])
    check(len(set(ids)) == n, "rows/unique_ids", len(set(ids)), n)
    check(all(ids != ""), "rows/nonempty_ids")
    check(np.all(np.isin(label_values, [0, 1])), "rows/binary_labels")
    check(np.all(np.isfinite(toxicity) & (toxicity >= 0) & (toxicity <= 1)), "rows/toxicity_range")
    check(np.array_equal(y, toxicity >= 0.5), "rows/label_annotation_threshold")
    check(np.all(np.isin(status, [-1, 0, 1])), "rows/identity_values")
    source_counts = dict(Counter(sources.tolist()))
    expected_sources = {Path(r["path"].replace("\\", "/")).name: r["evaluated_rows"] for r in final["test_inputs"]}
    same(expected_sources, source_counts, "rows/source_counts")
    for m in models:
        p, d = scores[m], decisions[m]
        check(np.all(np.isfinite(p) & (p >= 0) & (p <= 1)), "rows/probability_range/" + m)
        check(np.all(np.isin(d, [0, 1])), "rows/binary_decision/" + m)
        threshold = final["models"][m]["decision_threshold"]
        check(np.array_equal(d, p >= threshold), "rows/frozen_threshold/" + m)
        decisions[m] = d.astype(bool)

    recomputed = {}
    supplementary = {}
    for m in models:
        p, t = scores[m], final["models"][m]["decision_threshold"]
        slices = {}
        extended_slices = {}
        for i, g in enumerate(groups):
            present, absent = status[:, i] == 1, status[:, i] == 0
            a, b = evaluate(y[present], p[present], t), evaluate(y[absent], p[absent], t)
            slices[g] = {"mentioned": a, "known_complement": b,
                         "unknown_identity_rows": int(np.sum(status[:, i] == -1)),
                         "fpr_gap_vs_known_complement": a["fpr"] - b["fpr"]}
            extended_slices[g] = {"mentioned": extended(y[present], p[present], t),
                                  "known_complement": extended(y[absent], p[absent], t),
                                  "unknown": extended(y[status[:, i] == -1], p[status[:, i] == -1], t)}
        recomputed[m] = {"decision_threshold": t, "overall": evaluate(y, p, t), "groups": slices,
                         "fpr_gap_max_minus_min": float(np.ptp([slices[g]["mentioned"]["fpr"] for g in groups]))}
        same(final["models"][m], recomputed[m], "primary_metrics/" + m)
        mentioned = [extended_slices[g]["mentioned"] for g in groups]
        supplementary[m] = {
            "overall": extended(y, p, t), "groups": extended_slices,
            "mention_group_gaps": {k: float(np.ptp([v[k] for v in mentioned]))
                                   for k in ("fpr", "fnr", "recall", "selection_rate", "mean_probability")},
            "known_annotation_subset": extended(y[np.all(status >= 0, axis=1)], p[np.all(status >= 0, axis=1)], t),
            "at_baseline_threshold": extended(y, p, final["models"]["baseline"]["decision_threshold"]),
        }
        gaps = supplementary[m]["mention_group_gaps"]
        gaps["max_fpr_or_fnr_gap"] = max(gaps["fpr"], gaps["fnr"])
        supplementary[m]["mean_probability_group_vs_known_complement_differences"] = {
            g: extended_slices[g]["mentioned"]["mean_probability"] - extended_slices[g]["known_complement"]["mean_probability"]
            for g in groups}
        supplementary[m]["group_vs_known_complement_differences"] = {
            g: {metric: extended_slices[g]["mentioned"][metric] - extended_slices[g]["known_complement"][metric]
                for metric in ("selection_rate", "mean_probability", "fpr", "fnr", "recall", "label_prevalence")}
            for g in groups}

    comparisons = [("cda", "baseline"), ("dup", "baseline"), ("soft_dp", "baseline"), ("cda", "dup")]
    paired = {}
    for m, ref in comparisons:
        group_counts = {g: {name: transitions(y[status[:, i] == value], decisions[ref][status[:, i] == value],
                                               decisions[m][status[:, i] == value])
                            for value, name in [(1, "mentioned"), (0, "known_complement"), (-1, "unknown")]}
                        for i, g in enumerate(groups)}
        paired[m + "_minus_" + ref] = {"model": m, "reference": ref,
                                       "overall": transitions(y, decisions[ref], decisions[m]), "groups": group_counts}
    error_report = reports["verification_results/error_analysis/error_analysis.json"]
    same(error_report["comparisons"], paired, "paired_error_counts")
    by_source = {}
    by_source_extended = {}
    for source in source_counts:
        is_source = sources == source
        model_results = {}
        for m in models:
            slices = {}
            for i, g in enumerate(groups):
                mask = is_source & ~y & (status[:, i] == 1)
                neg, fp = int(mask.sum()), int(np.sum(mask & decisions[m]))
                slices[g] = {"non_toxic": neg, "fp": fp, "fpr": safe_ratio(fp, neg)}
            model_results[m] = {"fpr_gap_max_minus_min": float(np.ptp([slices[g]["fpr"] for g in groups])), "groups": slices}
        by_source[source] = {"rows": int(is_source.sum()), "models": model_results}
        by_source_extended[source] = {
            m: {"overall": extended(y[is_source], scores[m][is_source], final["models"][m]["decision_threshold"]),
                "groups": {g: extended(y[is_source & (status[:, i] == 1)], scores[m][is_source & (status[:, i] == 1)],
                                       final["models"][m]["decision_threshold"]) for i, g in enumerate(groups)}}
            for m in models}
    same(error_report["fpr_by_test_source"], by_source, "per_source_metrics")



    code = y.astype(np.int64)
    for i, flag in enumerate([*(status.T == 1), *decisions.values()], 1):
        code += flag.astype(np.int64) * (2 ** i)
    values, frequency = np.unique(code, return_counts=True)
    bsettings = {k: final["bootstrap"][k] for k in ("replicates", "seed", "confidence_level")}
    rng = np.random.default_rng(bsettings["seed"])
    sample_counts = rng.multinomial(n, frequency / n, size=bsettings["replicates"])
    positives = (values % 2).astype(bool)
    scope_masks = {"overall": np.ones(len(values), dtype=bool),
                   **{g: ((values // (2 ** (i + 1))) % 2).astype(bool) for i, g in enumerate(groups)}}
    boot_rates = {}
    for j, m in enumerate(models, 1 + len(groups)):
        predicted = ((values // (2 ** j)) % 2).astype(bool)
        rates = {}
        for scope, mask in scope_masks.items():
            negative, positive = mask & ~positives, mask & positives
            rates[scope + "_fpr"] = (sample_counts @ (negative & predicted)) / (sample_counts @ negative)
            rates[scope + "_fnr"] = (sample_counts @ (positive & ~predicted)) / (sample_counts @ positive)
        rates["recall"] = 1 - rates["overall_fnr"]
        rates["max_minus_min_fpr"] = np.ptp(np.stack([rates[g + "_fpr"] for g in groups]), axis=0)
        rates["fnr_gap_max_minus_min"] = np.ptp(np.stack([rates[g + "_fnr"] for g in groups]), axis=0)
        boot_rates[m] = rates
    primary_keys = ["overall_fpr", "recall", *[g + "_fpr" for g in groups], "max_minus_min_fpr"]

    def point_metric(model, key):
        result = supplementary[model]
        if key == "recall":
            return result["overall"]["recall"]
        if key in ("max_minus_min_fpr", "fpr_gap_max_minus_min"):
            return result["mention_group_gaps"]["fpr"]
        if key == "fnr_gap_max_minus_min":
            return result["mention_group_gaps"]["fnr"]
        scope, measure = key.rsplit("_", 1)
        return result["overall"][measure] if scope == "overall" else result["groups"][scope]["mentioned"][measure]

    boot_output = {}
    boot_extra = {}
    tail = (1 - bsettings["confidence_level"]) / 2
    for m, ref in comparisons:
        estimates = {}
        for metric in boot_rates[m]:
            delta = boot_rates[m][metric] - boot_rates[ref][metric]
            valid = delta[np.isfinite(delta)]
            lo, hi = np.quantile(valid, [tail, 1 - tail])
            estimates[metric] = {"difference": point_metric(m, metric) - point_metric(ref, metric),
                                 "lower": float(lo), "upper": float(hi), "valid_replicates": len(valid)}
        boot_extra[m + "_minus_" + ref] = estimates
        boot_output[m + "_minus_" + ref] = {k: estimates[k] for k in primary_keys}
    same(final["bootstrap"]["comparisons"], boot_output, "row_bootstrap")



    cluster = reports["verification_results/robustness/cluster_bootstrap.json"]
    for pair, metrics in cluster["bootstrap"]["comparisons"].items():
        m, ref = pair.split("_minus_")
        for metric, estimate in metrics.items():
            same(estimate["difference"], point_metric(m, metric) - point_metric(ref, metric),
                 "cluster_point_estimates/" + pair + "/" + metric)
    cd = cluster["cluster_diagnostics"]
    check(cd["comments"] == n, "cluster_diagnostics/comments")
    check(cd["comments"] - cd["clusters"] == cd["duplicates_beyond_first_comment"], "cluster_diagnostics/duplicate_arithmetic")
    check(cd["comments_in_clusters_with_duplicates"] - cd["clusters_with_duplicates"] == cd["duplicates_beyond_first_comment"],
          "cluster_diagnostics/duplicate_cluster_arithmetic")



    qualitative = reports["verification_results/error_analysis/qualitative_examples.json"]
    example_count = 0
    for category, selection in qualitative["selections"].items():
        m, ref = selection["comparison"]
        scope = np.ones(n, dtype=bool) if selection["group"] is None else status[:, groups.index(selection["group"])] == 1
        transition = category.rsplit("_", 2)[-2:]
        kind = "_".join(transition)
        masks = {"fixed_fp": ~y & decisions[ref] & ~decisions[m], "new_fp": ~y & ~decisions[ref] & decisions[m],
                 "fixed_fn": y & ~decisions[ref] & decisions[m], "new_fn": y & decisions[ref] & ~decisions[m]}
        eligible = np.flatnonzero(scope & masks[kind])
        same(selection["total_transitions"], len(eligible), "qualitative/" + category + "/transition_count")
        ranked = sorted(eligible, key=lambda i: hashlib.sha256(f"42:{category}:{ids[i]}".encode()).digest())
        expected_ids = [str(ids[i]) for i in ranked[:len(selection["examples"])]]
        same(expected_ids, [e["id"] for e in selection["examples"]], "qualitative/" + category + "/deterministic_ids")
        for ex in selection["examples"]:
            example_count += 1
            i = id_index[ex["id"]]
            same(ex["source"], str(sources[i]), "qualitative/" + ex["id"] + "/source")
            same(ex["label"], int(y[i]), "qualitative/" + ex["id"] + "/label")
            same(ex["toxicity_score"], float(toxicity[i]), "qualitative/" + ex["id"] + "/toxicity")
            same(ex["membership"], {g: int(status[i, j]) for j, g in enumerate(groups)}, "qualitative/" + ex["id"] + "/membership")
            for model, detail in ex["decisions"].items():
                same(detail, {"p_toxic": float(scores[model][i]), "threshold": final["models"][model]["decision_threshold"],
                              "prediction": int(decisions[model][i])}, "qualitative/" + ex["id"] + "/" + model)


    arithmetic_scopes = []
    def walk(value, location):
        if isinstance(value, dict):
            keys = {"rows", "toxic", "non_toxic", "tp", "fp", "tn", "fn"}
            if keys <= value.keys():
                arithmetic_scopes.append(location)
                identities = {"rows": value["tp"] + value["fp"] + value["tn"] + value["fn"],
                              "toxic": value["tp"] + value["fn"], "non_toxic": value["fp"] + value["tn"]}
                for k, v in identities.items():
                    same(value[k], v, "json_arithmetic/" + location + "/" + k)
                for key, num, den in [("recall", value["tp"], value["toxic"]), ("fpr", value["fp"], value["non_toxic"]),
                                      ("fnr", value["fn"], value["toxic"])]:
                    if key in value:
                        same(value[key], safe_ratio(num, den), "json_arithmetic/" + location + "/" + key)
            for k, v in value.items():
                walk(v, location + "/" + str(k))
        elif isinstance(value, list):
            for i, v in enumerate(value):
                walk(v, location + "/" + str(i))
    for name, report in reports.items():
        walk(report, name)

    eo = reports["verification_results/exploratory_soft_eo/soft_eo_results.json"]
    check(sha256(vr / "final_evaluation/test_results.json") == eo["frozen_test"]["report_sha256"], "cross_file/eo_primary_report_hash")
    check(sha256(csv_path) == eo["frozen_test"]["predictions_sha256"], "cross_file/eo_primary_predictions_hash")
    check(sha256(vr / "exploratory_soft_eo" / eo["selected"]["weights"]["name"]) == eo["selected"]["weights"]["sha256"],
          "cross_file/eo_weights_hash")
    check(eo["test_rows"] == n, "cross_file/eo_rows")
    for scope in ["overall", *groups]:
        recorded = eo["test"]["overall"] if scope == "overall" else eo["test"]["groups"][scope]["mentioned"]
        expected = recomputed["baseline"]["overall"] if scope == "overall" else recomputed["baseline"]["groups"][scope]["mentioned"]
        for key in ("rows", "toxic", "non_toxic"):
            same(recorded[key], expected[key], "cross_file/eo_support/" + scope + "/" + key)

    known = np.all(status >= 0, axis=1)
    overlaps = {groups[i] + "+" + groups[j]: int(np.sum((status[:, i] == 1) & (status[:, j] == 1)))
                for i, j in combinations(range(len(groups)), 2)}
    dataset = {
        "rows": n, "unique_ids": len(set(ids)), "source_counts": source_counts,
        "toxic": int(y.sum()), "non_toxic": int((~y).sum()), "toxic_prevalence": float(np.mean(y)),
        "known_all_selected_identities": int(known.sum()), "unknown_all_selected_identities": int(np.sum(np.all(status == -1, axis=1))),
        "mixed_missingness_rows": int(np.sum(np.any(status < 0, axis=1) & np.any(status >= 0, axis=1))),
        "known_identity_coverage": float(np.mean(known)), "group_overlap_rows": overlaps,
        "multi_mention_rows": int(np.sum(np.sum(status == 1, axis=1) > 1)),
        "groups": {g: {"mentioned": int(np.sum(status[:, i] == 1)), "known_complement": int(np.sum(status[:, i] == 0)),
                        "unknown": int(np.sum(status[:, i] == -1))} for i, g in enumerate(groups)},
    }
    output = {
        "audit_scope": "Independent numerical verification from supplied predictions; no original project modules imported.",
        "software": {"python": platform.python_version(), "numpy": np.__version__},
        "source_predictions_sha256": sha256(csv_path),
        "status": "PASS" if not failed else "FAIL", "checks_by_category": dict(checked), "checks_total": sum(checked.values()),
        "failures": failed, "verified_manifest_files": verified_hashes, "dataset": dataset,
        "primary_metrics": recomputed, "supplementary_metrics": supplementary,
        "paired_errors": paired, "per_source_metrics": by_source_extended,
        "bootstrap": {**bsettings, "method": "Paired iid comment bootstrap; joint-outcome multinomial tabulation",
                      "comparisons": boot_extra},
        "qualitative_examples_metadata_verified": example_count,
        "confusion_matrices_arithmetically_verified": len(arithmetic_scopes),
        "cluster_diagnostics_as_recorded_not_independently_recomputed": cd,
        "limitations": [
            "This prediction-only audit does not read raw texts to check data provenance, original annotations or split leakage.",
            "No training or model re-inference is claimed by this prediction-only check.",
            "Cluster assignments are absent; cluster point estimates and arithmetic were checked, but normalized-text membership and cluster interval bounds were not regenerated.",
            "Soft-EO report arithmetic and artifact links were checked; its row predictions, AP and intervals were outside this check.",
            "The qualitative example IDs, probabilities, classes and deterministic selection were checked; reviewing paraphrases requires the original texts.",
            "Bootstrap uncertainty is conditional on the fitted models and frozen thresholds; it does not include training, split or hyperparameter-selection uncertainty.",
            "The many pointwise 95% bootstrap intervals are not adjusted for multiple comparisons and should not be read as a simultaneous family-wide guarantee.",
            "Fairness calculations describe overlapping identity-mention slices, not the religion or demographic identity of authors.",
        ],
    }
    (out / "independent_verification.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    flat = []
    for m in models:
        overall = supplementary[m]["overall"]
        gaps = supplementary[m]["mention_group_gaps"]
        flat.append({"model": m, "threshold": final["models"][m]["decision_threshold"],
                     **{k: overall[k] for k in ["accuracy", "precision", "recall", "f1", "balanced_accuracy", "fpr", "fnr", "average_precision", "roc_auc"]},
                     **{(k if k.endswith("_gap") else k + "_gap"): v for k, v in gaps.items()}})
    with (out / "supplementary_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0])); writer.writeheader(); writer.writerows(flat)
    lines = ["# Independent verification of the supplied results", "", f"**{output['status']}**: {sum(checked.values()):,} numerical and integrity checks; {len(failed)} failures.", "",
             f"All {n:,} saved rows were read. Every label, probability range and frozen-threshold decision was checked. All primary confusion matrices, AP values, subgroup comparisons, per-source FPRs, paired-error counts and 2,000-replicate row-bootstrap intervals were independently recomputed.", "",
             "This is numerical verification of the available artifacts. Raw input CSVs are required for an independent training and raw-text inference run.", "",
             "## Overall results", "", "| Model | Accuracy | Precision | Recall | F1 | FPR | AP | FPR gap | FNR gap | Decision-rate gap |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in flat:
        lines.append(f"| {r['model']} | {r['accuracy']:.4%} | {r['precision']:.4%} | {r['recall']:.4%} | {r['f1']:.4%} | {r['fpr']:.4%} | {r['average_precision']:.6f} | {r['fpr_gap']*100:.4f} pp | {r['fnr_gap']*100:.4f} pp | {r['selection_rate_gap']*100:.4f} pp |")
    lines += ["", "Gaps compare the maximum and minimum among Christian-, Jewish- and Muslim-mention slices. They are overlapping text slices. The decision-rate gap is the thresholded demographic-parity-style diagnostic; the soft-DP training penalty compares mean scores to each group's known complement and is a different quantity.", "", "## Data coverage", "",
              f"Only {dataset['known_all_selected_identities']:,}/{n:,} rows ({dataset['known_identity_coverage']:.2%}) have known annotations for all three selected identities. Unknown annotations are excluded from each group-versus-known-complement comparison, but these comments remain in the overall model and overall metrics.", "",
              "## What was not independently reproduced", ""]
    lines.extend("- " + x for x in output["limitations"])
    if failed:
        lines += ["", "## Failures", "", "```json", json.dumps(failed, indent=2), "```"]
    (out / "INDEPENDENT_VERIFICATION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": output["status"], "rows": n, "checks": sum(checked.values()), "failures": len(failed),
                      "output": str(out), "summary": flat}, indent=2))
    if failed:
        print(json.dumps(failed[:15], indent=2))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
