"""Prepare leakage-free Jigsaw CSV splits and audit train and validation."""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from civil_comments_audit import build_report, checked_rows, open_csv, read_csv, text_fingerprint


DEFAULT_SOURCE = Path("data/raw/train.csv")
DEFAULT_OUTPUT = Path("artifacts/audit")
DEFAULT_SEED = 42
REPORT_NAME = "civil_comments_audit.json"


def inspect_csv(path):
    with open_csv(path) as (reader, text_field, label_field):
        if next(checked_rows(reader, path), None) is None:
            raise ValueError(f"{path}: no data rows")
        return {"path": str(path), "text_column": text_field, "toxicity_column": label_field}


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def holdout_keys(test_paths):
    ids, texts = set(), set()
    for path in test_paths:
        with open_csv(path) as (reader, text_field, _):
            for row in checked_rows(reader, path):
                ids.add(row["id"])
                texts.add(text_fingerprint(row[text_field]))
    return ids, texts


def assign_split(fingerprint, seed_prefix, has_external_test):
    digest = hashlib.sha256(seed_prefix + fingerprint).digest()
    bucket = int.from_bytes(digest[:8], "big") % 100
    if bucket < 80:
        return "train"
    if has_external_test or bucket < 90:
        return "validation"
    return "test"


def write_splits(source, test_paths, destination, seed):
    test_ids, test_texts = holdout_keys(test_paths)
    names = ("train", "validation") if test_paths else ("train", "validation", "test")
    paths = {name: destination / f"{name}.csv" for name in names}
    counts = dict.fromkeys(names, 0)
    excluded = Counter({"rows": 0, "matching_test_id": 0, "matching_test_text": 0})
    source_ids = set()
    seed_prefix = f"{seed}:".encode("ascii")

    with open_csv(source) as (reader, text_field, _), ExitStack() as stack:
        writers = {}
        for name, path in paths.items():
            stream = stack.enter_context(path.open("w", encoding="utf-8", newline=""))
            writers[name] = csv.DictWriter(stream, fieldnames=reader.fieldnames)
            writers[name].writeheader()

        for row in checked_rows(reader, source):
            row_id = row["id"]
            if row_id in source_ids:
                raise ValueError(f"{source}:{reader.line_num}: duplicate id")
            source_ids.add(row_id)
            fingerprint = text_fingerprint(row[text_field])
            matches_id = row_id in test_ids
            matches_text = fingerprint in test_texts
            if matches_id or matches_text:
                excluded["rows"] += 1
                excluded["matching_test_id"] += matches_id
                excluded["matching_test_text"] += matches_text
                continue
            name = assign_split(fingerprint, seed_prefix, bool(test_paths))
            writers[name].writerow(row)
            counts[name] += 1

    if any(count == 0 for count in counts.values()):
        raise ValueError(f"Empty split after partitioning: {counts}")
    outputs = {
        name: {"path": path.name, "rows": counts[name], "sha256": sha256_file(path)}
        for name, path in paths.items()
    }
    return paths, outputs, excluded


def prepare(source, test_paths, inputs, output, seed):
    if output.exists():
        raise FileExistsError(f"{output} already exists. Use --out-dir for a new run.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".jigsaw-", dir=output.parent) as temp:
        staged = Path(temp) / "run"
        staged.mkdir()
        paths, outputs, excluded = write_splits(source, test_paths, staged, seed)
        report = build_report(read_csv(paths["train"]), read_csv(paths["validation"]), "Jigsaw CSV")
        if report["validation"]["counts"]["rows_matching_train_text"]:
            raise ValueError("Normalized text overlaps between generated train and validation")

        report["partition"] = {
            "seed": seed,
            "assignment": "sha256(ascii(seed + ':') + sha256(normalized_text_utf8)); first 8 bytes big-endian modulo 100",
            "target_fractions": {"train": 0.8, "validation": 0.2} if test_paths else {
                "train": 0.8, "validation": 0.1, "test": 0.1,
            },
            "inputs": {
                "source": {**inputs["source"], "sha256": sha256_file(source)},
                "external_test": [
                    {**info, "sha256": sha256_file(path)}
                    for info, path in zip(inputs["external_test"], test_paths)
                ],
            },
            "outputs": outputs,
            "source_rows_excluded_for_external_test_overlap": excluded,
        }
        (staged / REPORT_NAME).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staged.rename(output)
    return report


def print_summary(report, output):
    for name in ("train", "validation"):
        split = report[name]
        counts = split["counts"]
        print(f"\n{name}: {counts['rows']:,} rows, {counts['toxic']:,} toxic, "
              f"{counts['non_toxic']:,} non-toxic, {counts['missing_toxicity']:,} unknown toxicity")
        print(f"  {'Group':<10} {'Toxic':>8} {'Non-toxic':>10} {'Unknown ID':>11}")
        for group, group_counts in split["groups"].items():
            print(f"  {group:<10} {group_counts['toxic']:>8,} {group_counts['non_toxic']:>10,} "
                  f"{group_counts['missing_identity']:>11,}")
        overlaps = [f"{pair}={count:,}" for pair, count in split["group_overlap"].items() if count]
        print(f"  Pairwise co-mentions: {', '.join(overlaps) or 'none'}")
        print(f"  Duplicate text rows within split: {counts['duplicate_text_rows']:,}")
    matches = report["validation"]["counts"]["rows_matching_train_text"]
    selected = report["slice_recommendation"]["recommended_groups"]
    print(f"\nValidation rows matching train text: {matches:,}")
    print(f"Recommended slices: {', '.join(selected) or 'insufficient counts for the configured minimum'}")
    print(f"Audit and split manifest: {output / REPORT_NAME}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-csv", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--check-input", action="store_true", help="Check headers and the first row's shape only.")
    args = parser.parse_args()
    csv.field_size_limit(10_000_000)

    try:
        if not args.source_csv.is_file():
            raise FileNotFoundError(
                f"Missing source CSV: {args.source_csv}. Extract train.csv from the Kaggle "
                "Jigsaw Unintended Bias in Toxicity Classification archive."
            )
        test_paths = sorted(args.source_csv.parent.glob("test_*_expanded.csv"))
        if any(path.resolve() == args.source_csv.resolve() for path in test_paths):
            raise ValueError("An expanded test CSV cannot be the training source.")
        inputs = {
            "source": inspect_csv(args.source_csv),
            "external_test": [inspect_csv(path) for path in test_paths],
        }
        if args.check_input:
            print(json.dumps(inputs, indent=2))
            return
        report = prepare(args.source_csv, test_paths, inputs, args.out_dir, args.seed)
        print_summary(report, args.out_dir)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Jigsaw preparation failed: {error}\n")


if __name__ == "__main__":
    main()
