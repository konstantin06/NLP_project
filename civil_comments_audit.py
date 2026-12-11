"""Audit Civil Comments training and validation data without loading test."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import sys
import unicodedata
from collections import Counter
from contextlib import contextmanager


GROUPS = ("christian", "jewish", "muslim", "female", "male")
GROUP_PAIRS = tuple(itertools.combinations(sorted(GROUPS), 2))
LABEL_THRESHOLD = 0.5
MIN_SLICE_COUNT = 100
TFDS_DATASET = "civil_comments/CivilCommentsIdentities:1.2.4"
NORMALIZATION = "Unicode NFKC, casefold, collapse whitespace and strip"


def parse_score(value):
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    score = float(value)
    if math.isnan(score):
        return None
    if not 0 <= score <= 1:
        raise ValueError(f"Annotation score outside [0, 1]: {score}")
    return score


@contextmanager
def open_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream, strict=True)
        fields = set(rows.fieldnames or ())
        if len(fields) != len(rows.fieldnames or ()):
            raise ValueError(f"{path}: duplicate column names")
        text_field = "text" if "text" in fields else "comment_text"
        label_field = "toxicity" if "toxicity" in fields else "target"
        missing = {"id", text_field, label_field, *GROUPS} - fields
        if missing:
            raise ValueError(f"{path}: missing columns: {', '.join(sorted(missing))}")
        yield rows, text_field, label_field


def checked_rows(reader, path):
    for row in reader:
        if None in row or None in row.values():
            raise ValueError(f"{path}:{reader.line_num}: unexpected number of CSV fields")
        if not row["id"].strip():
            raise ValueError(f"{path}:{reader.line_num}: empty id")
        yield row


def read_csv(path):
    with open_csv(path) as (reader, text_field, label_field):
        for row in checked_rows(reader, path):
            yield row[text_field], row[label_field], row


def read_tfds(data_dir, cache_only=False):
    try:
        import tensorflow_datasets as tfds
    except ImportError as error:
        raise ValueError("Install tensorflow and tensorflow-datasets, or pass CSV files.") from error

    datasets = tfds.load(
        TFDS_DATASET,
        split=["train", "validation"],
        data_dir=data_dir,
        download=not cache_only,
    )
    return tuple(
        ((row["text"], row["toxicity"], row) for row in tfds.as_numpy(dataset))
        for dataset in datasets
    )


def text_fingerprint(text):
    if isinstance(text, bytes):
        text = text.decode("utf-8")
    normalized = " ".join(unicodedata.normalize("NFKC", text or "").casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).digest()


BLANK_FINGERPRINT = text_fingerprint("")


def audit(rows, train_texts=None):
    counts = Counter({
        "rows": 0, "toxic": 0, "non_toxic": 0, "missing_toxicity": 0,
        "blank_text": 0, "duplicate_text_rows": 0, "rows_matching_train_text": 0,
        "unique_texts_matching_train": 0,
    })
    by_group = {
        group: Counter({
            "toxic": 0, "non_toxic": 0, "missing_toxicity": 0, "mentioned": 0,
            "known_below_threshold": 0, "complement_toxic": 0,
            "complement_non_toxic": 0, "complement_missing_toxicity": 0,
            "missing_identity": 0, "unknown_identity_toxic": 0,
            "unknown_identity_non_toxic": 0, "unknown_identity_missing_toxicity": 0,
        })
        for group in GROUPS
    }
    overlaps = Counter({"+".join(pair): 0 for pair in GROUP_PAIRS})
    seen = set()

    for text, raw_toxicity, scores in rows:
        counts["rows"] += 1
        fingerprint = text_fingerprint(text)
        counts["blank_text"] += fingerprint == BLANK_FINGERPRINT
        duplicate = fingerprint in seen
        counts["duplicate_text_rows"] += duplicate
        if train_texts is not None and fingerprint in train_texts:
            counts["rows_matching_train_text"] += 1
            counts["unique_texts_matching_train"] += not duplicate
        seen.add(fingerprint)

        toxicity = parse_score(raw_toxicity)
        outcome = "missing_toxicity"
        if toxicity is not None:
            outcome = "toxic" if toxicity >= LABEL_THRESHOLD else "non_toxic"
        counts[outcome] += 1

        mentioned = set()
        for group in GROUPS:
            identity = parse_score(scores[group])
            group_counts = by_group[group]
            if identity is None:
                group_counts["missing_identity"] += 1
                group_counts[f"unknown_identity_{outcome}"] += 1
            elif identity >= LABEL_THRESHOLD:
                mentioned.add(group)
                group_counts["mentioned"] += 1
                group_counts[outcome] += 1
            else:
                group_counts["known_below_threshold"] += 1
                group_counts[f"complement_{outcome}"] += 1
        for first, second in itertools.combinations(sorted(mentioned), 2):
            overlaps[f"{first}+{second}"] += 1

    return {"counts": counts, "groups": by_group, "group_overlap": overlaps}, seen


def recommend_slices(train, validation):
    eligible = [
        group for group in GROUPS
        if all(
            split["groups"][group][count] >= MIN_SLICE_COUNT
            for split in (train, validation)
            for count in ("toxic", "non_toxic", "complement_toxic", "complement_non_toxic")
        )
    ]
    religious = [group for group in GROUPS[:3] if group in eligible]
    gender = [group for group in GROUPS[3:] if group in eligible]
    selected = religious if len(religious) >= 2 else gender if len(gender) == 2 else []
    return {
        "minimum_per_class_in_group_and_known_complement_per_split": MIN_SLICE_COUNT,
        "eligible_groups": eligible,
        "recommended_groups": selected,
    }


def build_report(train, validation, source):
    train_report, train_texts = audit(train)
    validation_report, _ = audit(validation, train_texts)
    if min(train_report["counts"]["rows"], validation_report["counts"]["rows"]) == 0:
        raise ValueError("Both splits must contain at least one row.")
    return {
        "source": source,
        "python_version": sys.version.split()[0],
        "annotation_threshold": LABEL_THRESHOLD,
        "text_normalization": NORMALIZATION,
        "train": train_report,
        "validation": validation_report,
        "slice_recommendation": recommend_slices(train_report, validation_report),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tfds", action="store_true", help="Use official TFDS splits.")
    mode.add_argument("--train-csv", help="Path to a pre-split training CSV.")
    parser.add_argument("--validation-csv", help="Path to a pre-split validation CSV.")
    parser.add_argument("--data-dir", help="Optional TFDS cache directory.")
    parser.add_argument("--cache-only", action="store_true", help="Disable TFDS downloads.")
    args = parser.parse_args()
    if bool(args.train_csv) != bool(args.validation_csv):
        parser.error("--train-csv and --validation-csv must be supplied together")
    if (args.data_dir or args.cache_only) and not args.tfds:
        parser.error("--data-dir and --cache-only require --tfds")
    csv.field_size_limit(10_000_000)

    try:
        if args.tfds:
            train, validation = read_tfds(args.data_dir, args.cache_only)
            source = TFDS_DATASET
        else:
            train = read_csv(args.train_csv)
            validation = read_csv(args.validation_csv)
            source = {"train": args.train_csv, "validation": args.validation_csv}
        report = build_report(train, validation, source)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Audit failed: {error}\n")

    json.dump(report, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
