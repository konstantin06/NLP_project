"""Draw deterministic train-only candidates for contextual CDA review."""

import argparse
import csv
import hashlib
import heapq
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from civil_comments_audit import LABEL_THRESHOLD, parse_score, read_csv
from train_baseline import audited_split


FORMS = {
    "christian": {"person": "Christian", "plural": "Christians", "adjective": "Christian"},
    "jewish": {"person": "Jew", "plural": "Jews", "adjective": "Jewish"},
    "muslim": {"person": "Muslim", "plural": "Muslims", "adjective": "Muslim"},
}
IDENTITY = re.compile(r"(?<![\w-])(?:christians?|muslims?|jewish|jews?)(?![\w-])", re.I)
CONTEXT = re.compile(
    r"\b(?:jesus|christ|allah|torah|quran|koran|bible|church(?:es)?|mosques?|synagogues?|israel\w*|"
    r"palestin\w*|islam\w*|christianity|judaism|sharia|holocaust|nazis?|hitler|antisemit\w*|"
    r"arabs?|hamas|isis|catholic\w*|protestant\w*|evangelical\w*|sunni\w*|shia\w*)\b", re.I,
)
ADJECTIVE_NEXT = re.compile(
    r"\s+(?:man|woman|men|women|person|people|child|children|famil\w*|communiti?\w*|"
    r"friends?|neighbou?rs?|students?|citizens?|faith|religion|groups?|leaders?|voters?|"
    r"population|members?|beliefs?|traditions?|world|country|countries|schools?)\b", re.I,
)


def replacement_forms(text, groups):
    hits = list(IDENTITY.finditer(text))
    if len(hits) != 1 or CONTEXT.search(text):
        return None
    hit = hits[0]
    token = hit.group()
    lower = token.lower()
    category = "person"
    if lower in ("christians", "muslims", "jews"):
        category = "plural"
    elif lower == "jewish" or (lower != "jew" and ADJECTIVE_NEXT.match(text, hit.end())):
        category = "adjective"
    source = "jewish" if lower.startswith("jew") else lower.rstrip("s")
    variants = {}
    for group in groups:
        if group != source:
            term = FORMS[group][category]
            if token.isupper():
                term = term.upper()
            elif token.islower():
                term = term.lower()
            variants[group] = text[:hit.start()] + term + text[hit.end():]
    return source, category, variants


def draw_candidates(path, config):
    groups = config["groups"]
    settings = config["cda"]
    quota = settings["review_candidates_per_group_and_label"]
    seed = settings["review_seed"]
    eligible = Counter()
    selected = defaultdict(list)
    for text, raw_toxicity, row in read_csv(path):
        if not IDENTITY.search(text) or len(text.split()) > settings["maximum_words"]:
            continue
        proposal = replacement_forms(text, groups)
        if proposal is None:
            continue
        source, category, variants = proposal
        grades = {group: parse_score(row[group]) for group in groups}
        if any(score is None or (score >= LABEL_THRESHOLD) != (group == source) for group, score in grades.items()):
            continue
        toxicity = parse_score(raw_toxicity)
        if toxicity is None:
            continue
        label = int(toxicity >= LABEL_THRESHOLD)
        stratum = (source, label)
        eligible[stratum] += 1
        ranking = int.from_bytes(hashlib.sha256(f"{seed}:{row['id']}".encode()).digest(), "big")
        heap = selected[stratum]
        if len(heap) < quota or ranking < -heap[0][0]:
            candidate = {"id": row["id"], "source_group": source, "form": category, "label": label,
                         "toxicity_score": toxicity, "identity_scores": grades, "original": text, "variants": variants}
            entry = (-ranking, row["id"], candidate)
            if len(heap) < quota:
                heapq.heappush(heap, entry)
            else:
                heapq.heapreplace(heap, entry)

    strata = list(itertools.product(groups, (0, 1)))
    candidates = [candidate for stratum in strata for _, _, candidate in sorted(selected[stratum], reverse=True)]
    if any(not selected[stratum] for stratum in strata):
        raise ValueError(f"CDA candidates are missing from at least one group/label stratum: {eligible}")
    return candidates, {f"{group}:{label}": eligible[group, label] for group, label in strata}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("experiment_config.json"))
    parser.add_argument("--audit-report", type=Path, default=Path("artifacts/audit/civil_comments_audit.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/cda_candidates.json"))
    args = parser.parse_args()
    csv.field_size_limit(10_000_000)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    audit = json.loads(args.audit_report.read_text(encoding="utf-8"))
    train_csv = audited_split(args.audit_report, audit, "train")
    candidates, eligible = draw_candidates(train_csv, config)
    report = {"train_sha256": audit["partition"]["outputs"]["train"]["sha256"], "settings": config["cda"],
              "eligible_by_source_and_label": eligible, "candidates": candidates}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"{len(candidates)} candidates from strata {eligible}. Saved to {args.output}")


if __name__ == "__main__":
    main()
