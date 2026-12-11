"""Meaningful regression checks for Project 3; no raw Jigsaw download is needed.

Run from the project directory with ``python test_project.py``. If this file is
kept elsewhere, set PROJECT3_ROOT to the directory containing the project code.
The integration test writes only to a temporary directory and creates its own
small, explicitly synthetic CSV corpus. Synthetic scores are never evidence
about Jigsaw performance.
"""

import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(os.environ.get("PROJECT3_ROOT", Path(__file__).resolve().parent))
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import analyze_cluster_robustness as cluster
import analyze_errors as errors
import civil_comments_audit as audit
import evaluate_experiment as evaluation
import explore_equalized_odds as eo
import prepare_cda as cda
import prepare_jigsaw as preparation
import toxicity_evaluation as metrics
import toxicity_model as model
import train_baseline as baseline
import train_interventions as interventions

GROUPS = ["christian", "jewish", "muslim"]


def write_rows(path, rows):
    fields = ["id", "comment_text", "target", *audit.GROUPS]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def row(row_id, text, label, group="christian", unknown=False):
    return {"id": str(row_id), "comment_text": text, "target": str(label),
            **{name: ("" if unknown else str(int(name == group))) for name in audit.GROUPS}}


class CoreTests(unittest.TestCase):
    def test_annotation_missing_and_invalid_values(self):
        for value in (None, "", "  ", "NaN", float("nan")):
            self.assertIsNone(audit.parse_score(value))
        for value in (-0.1, 1.1, float("inf"), "not-a-score"):
            with self.assertRaises(ValueError):
                audit.parse_score(value)
        self.assertEqual(audit.parse_score("0.5"), 0.5)

    def test_normalization_keeps_unicode_equivalent_text_together(self):
        texts = ["  ＭＵＳＬＩＭ\tStraße\n", "muslim strasse", b"MUSLIM STRASSE"]
        self.assertEqual(len({audit.text_fingerprint(text) for text in texts}), 1)
        for external in (True, False):
            assignments = [preparation.assign_split(audit.text_fingerprint(text), b"42:", external)
                           for text in texts]
            self.assertEqual(len(set(assignments)), 1)

    def test_split_excludes_test_id_and_normalized_text(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = directory / "source.csv"
            test = directory / "test_private_expanded.csv"
            records = [row(i, f"ordinary training comment {i}", i % 2) for i in range(300)]
            records.extend([row("id-match", "distinct original text", 0),
                            row("text-match", "  MUSLIM  text\n", 1)])
            write_rows(source, records)
            write_rows(test, [row("id-match", "different test text", 0),
                              row("external", "muslim text", 1)])
            target = directory / "split"
            target.mkdir()
            paths, outputs, excluded = preparation.write_splits(source, [test], target, 42)
            self.assertEqual(excluded["rows"], 2)
            self.assertEqual(excluded["matching_test_id"], 1)
            self.assertEqual(excluded["matching_test_text"], 1)
            self.assertEqual(sum(value["rows"] for value in outputs.values()), 300)
            train_fingerprints = {audit.text_fingerprint(text) for text, _, _ in audit.read_csv(paths["train"])}
            val_fingerprints = {audit.text_fingerprint(text) for text, _, _ in audit.read_csv(paths["validation"])}
            self.assertFalse(train_fingerprints & val_fingerprints)

    def test_duplicate_source_ids_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = directory / "source.csv"
            write_rows(source, [row(1, "first comment", 0), row(1, "different comment", 1)])
            with self.assertRaisesRegex(ValueError, "duplicate id"):
                preparation.write_splits(source, [], directory, 42)

    def test_audit_unknown_is_not_known_complement(self):
        records = [row(1, "one", 0), row(2, "two", 1, unknown=True),
                   row(3, "three", 1, "jewish")]
        report, _ = audit.audit((r["comment_text"], r["target"], r) for r in records)
        g = report["groups"]["christian"]
        self.assertEqual(g["mentioned"], 1)
        self.assertEqual(g["known_below_threshold"], 1)
        self.assertEqual(g["missing_identity"], 1)
        self.assertEqual(g["complement_toxic"], 1)

    def test_tfidf_vocabulary_uses_document_frequency_and_lexical_ties(self):
        texts = ["zeta zeta zeta alpha", "alpha beta", "beta"]
        vectorizer = model.fit_tfidf(iter(texts), max_features=2, min_df=1, sublinear_tf=True)
        self.assertEqual(vectorizer.vocabulary_, {"alpha": 0, "beta": 1})
        np.testing.assert_allclose(vectorizer.idf_, [1 + np.log(4 / 3)] * 2)

    def test_tfidf_matches_sklearn_with_same_fixed_vocabulary(self):
        texts = ["Alpha alpha beta", "beta gamma delta", "alpha gamma"]
        observed = model.fit_tfidf(iter(texts), max_features=100, min_df=1, sublinear_tf=True)
        reference = TfidfVectorizer(vocabulary=observed.vocabulary_, sublinear_tf=True, dtype=np.float64)
        reference.fit(texts)
        np.testing.assert_allclose(observed.idf_, reference.idf_, rtol=0, atol=1e-14)
        heldout = ["ALPHA alpha unknown", "delta beta", ""]
        np.testing.assert_allclose(observed.transform(heldout).toarray(),
                                   reference.transform(heldout).toarray(), rtol=0, atol=1e-14)

    def test_analytic_gradients_baseline_dp_and_conditional_eo(self):
        rng = np.random.default_rng(20261211)
        features = sparse.csr_matrix(rng.normal(size=(24, 7)))
        labels = np.tile([False, True], 12)
        membership = np.array([[1, 0, -1], [1, 0, -1], [0, 1, 0], [0, 1, 0],
                               [0, 0, 1], [0, 0, 1]] * 4, dtype=np.int8)
        parameters = rng.normal(size=8) / 3
        for name, penalty, contrasts in (
            ("baseline", 0.0, None),
            ("soft_dp", 1.3, model.group_contrasts(membership)),
            ("soft_eo", 1.3, model.group_contrasts(eo.conditional_groups(membership, labels))),
        ):
            with self.subTest(objective=name):
                matrices = [features[:11], features[11:]]
                value, analytic = model.logistic_objective(parameters, matrices, labels, 0.04, penalty, contrasts)
                h = 1e-6
                numerical = np.array([
                    (model.logistic_objective(parameters + h * np.eye(8)[j], matrices, labels, 0.04, penalty, contrasts)[0]
                     - model.logistic_objective(parameters - h * np.eye(8)[j], matrices, labels, 0.04, penalty, contrasts)[0]) / (2 * h)
                    for j in range(8)
                ])
                np.testing.assert_allclose(analytic, numerical, rtol=1e-6, atol=2e-9)
                print(f"Gradient {name}: max abs error={np.max(np.abs(analytic - numerical)):.3g}")
                self.assertTrue(np.isfinite(value))

    def test_objective_is_independent_of_batch_partition(self):
        rng = np.random.default_rng(8)
        features = sparse.csr_matrix(rng.normal(size=(18, 5)))
        labels = np.tile([False, True], 9)
        parameters = rng.normal(size=6)
        together = model.logistic_objective(parameters, [features], labels, 0.2, 0)
        split = model.logistic_objective(parameters, [features[:3], features[3:10], features[10:]], labels, 0.2, 0)
        self.assertAlmostEqual(together[0], split[0])
        np.testing.assert_allclose(together[1], split[1], atol=1e-14)

    def test_group_contrasts_means_and_unknown_exclusion(self):
        membership = np.array([[1, 0], [0, 1], [-1, 0], [1, -1]])
        probabilities = np.array([0.2, 0.8, 0.3, 0.4])
        contrasts = model.group_contrasts(membership)
        np.testing.assert_allclose(contrasts.T @ probabilities, [-0.5, 0.55])
        self.assertEqual(contrasts[2, 0], 0)
        with self.assertRaises(ValueError):
            model.group_contrasts(np.ones((4, 1)))

    def test_logistic_optimum_matches_independent_sklearn_reference(self):
        rng = np.random.default_rng(53)
        features = rng.normal(size=(180, 6))
        labels = rng.random(180) < 1 / (1 + np.exp(-(features[:, 0] - features[:, 1] + 0.4)))
        l2 = 0.08
        fit = model.fit_logistic([sparse.csr_matrix(features)], labels, l2=l2, dp_lambda=0,
                                 max_iter=500, gtol=1e-11, ftol=1e-14)
        reference = LogisticRegression(C=1 / (len(labels) * l2), solver="lbfgs", tol=1e-11, max_iter=500)
        reference.fit(features, labels)
        self.assertTrue(fit.success)
        np.testing.assert_allclose(fit.x, np.r_[reference.coef_.ravel(), reference.intercept_], atol=2e-6, rtol=2e-6)

    def test_threshold_achieves_target_and_is_highest_valid_observed_value(self):
        labels = np.array([1, 1, 1, 1, 1, 0], dtype=bool)
        probabilities = np.array([0.1, 0.4, 0.4, 0.7, 0.9, 0.99])
        for target in (0.2, 0.4, 0.6, 0.8, 1.0):
            chosen = metrics.choose_recall_threshold(labels, probabilities, target)
            self.assertGreaterEqual(np.mean(probabilities[labels] >= chosen), target)
            for candidate in np.unique(probabilities[labels]):
                if candidate > chosen:
                    self.assertLess(np.mean(probabilities[labels] >= candidate), target)
        self.assertEqual(metrics.choose_recall_threshold(labels, probabilities, 0.8), 0.4)

    def test_threshold_invalid_target_and_no_positives(self):
        for target in (0, -0.5, 1.1):
            with self.assertRaises(ValueError):
                metrics.choose_recall_threshold(np.array([True]), np.array([0.3]), target)
        with self.assertRaises(ValueError):
            metrics.choose_recall_threshold(np.zeros(3, dtype=bool), np.zeros(3), 0.8)

    def test_slice_metrics_allow_overlaps_and_exclude_unknown_complements(self):
        labels = np.array([0, 0, 1, 1, 0], dtype=bool)
        scores = np.array([0.8, 0.2, 0.7, 0.1, 0.9])
        membership = np.array([[1, 1], [0, 0], [1, 0], [0, 1], [-1, -1]])
        result = metrics.evaluate_slices(labels, scores, 0.5, membership, ["a", "b"])
        self.assertEqual(result["overall"]["fp"], 2)
        for name in ("a", "b"):
            self.assertEqual(result["groups"][name]["mentioned"]["fp"], 1)
            self.assertEqual(result["groups"][name]["known_complement"]["fp"], 0)
            self.assertEqual(result["groups"][name]["unknown_identity_rows"], 1)

    def test_conditional_groups_exclude_the_opposite_true_class(self):
        membership = np.array([[1, -1, 0], [0, 1, 0]], dtype=np.int8)
        result = eo.conditional_groups(membership, np.array([False, True]))
        np.testing.assert_array_equal(result, [[1, -1, 0, -1, -1, -1], [-1, -1, -1, 0, 1, 0]])

    def test_cda_forms_context_filter_and_case(self):
        source, category, variants = cda.replacement_forms("The MUSLIMS are our neighbours.", GROUPS)
        self.assertEqual((source, category), ("muslim", "plural"))
        self.assertEqual(variants["jewish"], "The JEWS are our neighbours.")
        self.assertEqual(cda.replacement_forms("A Muslim woman arrived.", GROUPS)[2]["jewish"], "A Jewish woman arrived.")
        self.assertIsNone(cda.replacement_forms("Muslims meet Christians.", GROUPS))
        self.assertIsNone(cda.replacement_forms("A Muslim reads the Quran.", GROUPS))

    def test_cda_review_requires_all_candidates_and_valid_targets(self):
        candidates = {"train_sha256": "known", "settings": {"seed": 1}, "candidates": [{
            "id": "1", "source_group": "muslim", "label": 0, "toxicity_score": 0,
            "original": "A Muslim arrived", "variants": {"jewish": "A Jew arrived"}}]}
        config = {"cda": {"seed": 1}}
        with self.assertRaises(ValueError):
            interventions.reviewed_pairs(candidates, {}, "known", config)
        with self.assertRaises(ValueError):
            interventions.reviewed_pairs(candidates, {"1": {"reason": "x", "targets": ["christian"]}}, "known", config)
        pairs, _ = interventions.reviewed_pairs(candidates, {"1": {"reason": "x", "targets": ["jewish"]}}, "known", config)
        self.assertEqual(len(pairs), 1)

    def test_identical_models_have_zero_paired_bootstrap_differences(self):
        labels = np.array([0, 0, 1, 1] * 30, dtype=bool)
        membership = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]] * 30)

        membership[::12, 2] = 1
        decision = np.array([1, 0, 1, 0] * 30, dtype=bool)
        decisions = {name: decision.copy() for name in ("baseline", "cda", "dup", "soft_dp")}
        result = evaluation.paired_intervals(labels, membership, decisions, GROUPS,
                                             replicates=100, confidence_level=0.95, seed=3)
        for comparison in result.values():
            for entry in comparison.values():
                self.assertEqual(entry["difference"], 0)
                self.assertEqual(entry["lower"], 0)
                self.assertEqual(entry["upper"], 0)

    def test_cluster_bootstrap_point_and_signature_aggregation(self):
        labels = np.array([0, 0, 1, 1, 0, 1, 0, 1], dtype=bool)
        membership = np.array([[1, 1, 1]] * 8)
        before = np.array([1, 0, 1, 0, 0, 1, 1, 1], dtype=bool)
        after = np.array([0, 0, 1, 1, 0, 1, 1, 1], dtype=bool)
        decisions = {"baseline": before, "cda": after, "dup": before, "soft_dp": after}
        clusters = np.array([0, 0, 1, 2, 3, 3, 4, 4])
        names, counts = cluster.cluster_error_counts(labels, membership, decisions, GROUPS, clusters)
        point, intervals, signatures = cluster.cluster_intervals(counts, names, tuple(decisions), GROUPS,
                                         replicates=100, confidence_level=0.95, seed=42)
        self.assertAlmostEqual(point["baseline"]["overall_fpr"][0], 0.5)
        self.assertAlmostEqual(point["cda"]["overall_fpr"][0], 0.25)
        self.assertAlmostEqual(intervals["cda_minus_baseline"]["overall_fpr"]["difference"], -0.25)
        self.assertLessEqual(signatures, len(set(clusters)))

    def test_error_transition_accounting(self):
        labels = np.array([0, 0, 0, 1, 1, 1], dtype=bool)
        before = np.array([1, 0, 1, 0, 1, 0], dtype=bool)
        after = np.array([0, 1, 1, 1, 0, 0], dtype=bool)
        result = errors.paired_errors(labels, before, after)
        self.assertEqual((result["corrected_fp"], result["new_fp"], result["corrected_fn"], result["new_fn"]), (1, 1, 1, 1))


class SyntheticPipelineTests(unittest.TestCase):
    def test_train_augment_evaluate_and_cluster_pipeline(self):
        with tempfile.TemporaryDirectory() as temporary, threadpool_limits(limits=1):
            directory = Path(temporary)
            source = directory / "train.csv"
            test = directory / "test_private_expanded.csv"
            records = []
            for i in range(600):
                group = GROUPS[i % 3]
                token = {"christian": "Christian", "jewish": "Jewish", "muslim": "Muslim"}[group]
                label = (i // 3) % 2
                wording = "you are a hateful idiot" if label else "thank you for the thoughtful reply"
                records.append(row(f"train-{i}", f"A {token} person says {wording} sample{i}", label, group))
            test_rows = []
            for i in range(120):
                group = GROUPS[i % 3]
                token = {"christian": "Christian", "jewish": "Jewish", "muslim": "Muslim"}[group]
                label = (i // 3) % 2
                wording = "you are a hateful idiot" if label else "thank you for the thoughtful reply"
                test_rows.append(row(f"test-{i}", f"A {token} person says {wording} heldout{i // 6}", label, group))
            test_rows.append({**test_rows[0], "id": "test-duplicate-text"})
            write_rows(source, records)
            write_rows(test, test_rows)
            audit_directory = directory / "audit"
            report = preparation.prepare(source, [test],
                     {"source": preparation.inspect_csv(source), "external_test": [preparation.inspect_csv(test)]},
                     audit_directory, 42)
            audit_path = audit_directory / "civil_comments_audit.json"
            config = json.loads((PROJECT_ROOT / "experiment_config.json").read_text())
            config["tfidf"].update(max_features=1000, min_df=1)
            config["batch_size"] = 79
            config["logistic"].update(max_iter=1000)
            config["bootstrap"]["replicates"] = 60
            config["cda"]["review_candidates_per_group_and_label"] = 4
            config_path = directory / "config.json"
            config_path.write_text(json.dumps(config))
            base_directory = directory / "baseline"
            base_directory.mkdir()
            baseline.train_baseline(audit_path, config, base_directory)
            candidates, eligible = cda.draw_candidates(audit_directory / "train.csv", config)
            self.assertEqual(len(candidates), 24)
            candidates_path = directory / "candidates.json"
            candidates_path.write_text(json.dumps({"train_sha256": report["partition"]["outputs"]["train"]["sha256"],
                                                   "settings": config["cda"], "candidates": candidates}))
            review_path = directory / "review.json"
            review_path.write_text(json.dumps({r["id"]: {"reason": "Synthetic grammar fixture", "targets": list(r["variants"])}
                                               for r in candidates}))
            intervention_directory = directory / "interventions"
            intervention_directory.mkdir()
            args = SimpleNamespace(config=config_path, audit_report=audit_path, candidates=candidates_path,
                                   review=review_path, baseline_dir=base_directory)
            interventions.train(args, intervention_directory)
            test_directory = directory / "evaluation"
            test_directory.mkdir()
            evaluation.evaluate(SimpleNamespace(audit_report=audit_path, interventions_dir=intervention_directory), test_directory)
            test_report = json.loads((test_directory / "test_results.json").read_text())
            self.assertEqual(test_report["test_rows"], 121)
            labels, membership, decisions, sources, source_indices = errors.load_predictions(test_directory / "test_predictions.csv", test_report)
            errors.analyze(test_report, labels, membership, decisions)
            clusters, diagnostics = cluster.text_clusters(test_directory / "test_predictions.csv", test_report["test_inputs"], labels, sources)
            self.assertEqual(diagnostics["duplicates_beyond_first_comment"], 1)
            names, counts = cluster.cluster_error_counts(labels, membership, decisions, GROUPS, clusters)
            point, intervals, _ = cluster.cluster_intervals(counts, names, tuple(decisions), GROUPS, **config["bootstrap"])
            cluster.verify_point_estimates(point, test_report)
            exploratory_directory = directory / "exploratory"
            exploratory_directory.mkdir()


            frozen_path = intervention_directory / "validation_results.json"
            frozen = json.loads(frozen_path.read_text())
            frozen["software"] = {**frozen["software"], "numpy": "historical-version-fixture"}
            frozen_path.write_text(json.dumps(frozen))
            test_report["validation_manifest_sha256"] = preparation.sha256_file(frozen_path)
            (test_directory / "test_results.json").write_text(json.dumps(test_report))
            eo.run(SimpleNamespace(audit_report=audit_path, interventions_dir=intervention_directory,
                                   test_dir=test_directory), exploratory_directory)
            exploratory = json.loads((exploratory_directory / "soft_eo_results.json").read_text())
            self.assertEqual(exploratory["test_rows"], 121)
            self.assertTrue(exploratory["status"].startswith("Exploratory"))
            self.assertEqual(exploratory["software"], baseline.software_versions())


class PortabilityTests(unittest.TestCase):
    def test_explicit_raw_directory_resolves_windows_paths_with_hash_verification(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            csv_path = directory / "test_private_expanded.csv"
            csv_path.write_text("frozen-byte-fixture\n")
            manifest = {"partition": {"inputs": {"external_test": [{
                "path": r"C:\original\data\test_private_expanded.csv",
                "sha256": preparation.sha256_file(csv_path)}]}}}
            found = evaluation.test_inputs(directory / "audit.json", manifest, raw_data_dir=directory)
            self.assertEqual(found, [csv_path])
            csv_path.write_text("changed bytes\n")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                evaluation.test_inputs(directory / "audit.json", manifest, raw_data_dir=directory)

    def test_frozen_model_evaluation_accepts_explicit_data_and_vectorizer_relocation(self):
        import joblib
        with tempfile.TemporaryDirectory() as temporary, threadpool_limits(limits=1):
            directory = Path(temporary)
            raw = directory / "raw"
            raw.mkdir()
            csv_path = raw / "test_private_expanded.csv"
            records = [row(i, f"comment number{i}", (i // 3) % 2, GROUPS[i % 3]) for i in range(60)]
            write_rows(csv_path, records)
            original_raw_path = r"C:\missing\test_private_expanded.csv"
            outputs = {"train": {"sha256": "synthetic-train"}, "validation": {"sha256": "synthetic-val"}}
            manifest = {"partition": {"outputs": outputs, "inputs": {"external_test": [{
                "path": original_raw_path, "sha256": preparation.sha256_file(csv_path)}]}}}
            audit_path = directory / "audit.json"
            audit_path.write_text(json.dumps(manifest))
            vectorizer = model.fit_tfidf((r["comment_text"] for r in records), max_features=100, min_df=1, sublinear_tf=True)
            tfidf_path = directory / "tfidf.joblib"
            joblib.dump(vectorizer, tfidf_path)
            intervention_directory = directory / "interventions"
            intervention_directory.mkdir()
            models = {}
            for name in ("baseline", "cda", "dup", "soft_dp"):
                parameters = np.zeros(len(vectorizer.vocabulary_) + 1)
                models[name] = {"decision_threshold": 0.5,
                                "weights": interventions.store_weights(intervention_directory, name, parameters)}
            models["soft_dp"]["dp_lambda"] = 1.0
            pairs_path = intervention_directory / "cda_pairs.json"
            pairs_path.write_text("[]\n")
            config = json.loads((PROJECT_ROOT / "experiment_config.json").read_text())
            config["bootstrap"]["replicates"] = 30
            frozen = {"config": config, "data": outputs, "models": models,
                      "tfidf": {"path": r"C:\missing\tfidf.joblib", "sha256": preparation.sha256_file(tfidf_path)},
                      "cda": {"pairs_sha256": preparation.sha256_file(pairs_path)}}
            (intervention_directory / "validation_results.json").write_text(json.dumps(frozen))
            destination = directory / "evaluation"
            destination.mkdir()
            evaluation.evaluate(SimpleNamespace(audit_report=audit_path, interventions_dir=intervention_directory,
                                                raw_data_dir=raw, tfidf_path=tfidf_path), destination)
            result = json.loads((destination / "test_results.json").read_text())
            self.assertEqual(result["test_rows"], 60)
            self.assertEqual(result["models"]["baseline"]["overall"]["fp"], 30)
            self.assertEqual(json.loads(audit_path.read_text())["partition"]["inputs"]["external_test"][0]["path"], original_raw_path)
            labels, membership, decisions, sources, _ = errors.load_predictions(destination / "test_predictions.csv", result)
            relocated_test_inputs = [{**result["test_inputs"][0], "path": original_raw_path}]
            clusters, diagnostics = cluster.text_clusters(destination / "test_predictions.csv", relocated_test_inputs,
                                                           labels, sources, raw_data_dir=raw)
            self.assertEqual(diagnostics["clusters"], 60)


if __name__ == "__main__":
    unittest.main(verbosity=2)
