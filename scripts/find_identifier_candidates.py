"""List residual identifier candidates that the generic masker misses.

The masker in ``gizirag.anonymization`` only recognises hospital names written with an
upper-case prefix and capitalised words. This script runs looser patterns over the corpus
*after* masking (including ``configs/local_identifiers.txt``) and writes every candidate phrase
to a CSV in the git-ignored output folder for manual review. Nothing is printed except counts,
so the candidates never appear in a terminal log.

A phrase is kept when at least one word after the prefix is rare across the corpus, measured
as the number of documents that contain it (document frequency, df). Phrases whose words all
appear in more than ``--max-df`` documents are ordinary text such as "rumah sakit selama".

Usage::

    python scripts/find_identifier_candidates.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from gizirag.anonymization import IdentifierMasker, load_identifier_list
from gizirag.config import load_config
from gizirag.data import load_corpus, load_dataset, resolve_documents
from gizirag.gold import assign_gold

_FOLLOW = r"((?:[ \t]+[^\s.,;:()\[\]<>]+){1,4})"
PATTERNS: dict[str, re.Pattern[str]] = {
    "rumah_sakit": re.compile(r"(?i)\brumah[ \t]+sakit\b" + _FOLLOW),
    "rs_prefix": re.compile(
        r"(?i)(?:\b(?:rsud|rsup|rsia|rsab|rsj|rsi|rsu|rs)\b|\br\.s\.)\.?" + _FOLLOW
    ),
    "dr_name": re.compile(r"(?<!<RS>)(?<!<RS> )\b(?:dr|Dr|DR)\.?" + _FOLLOW),
    "facility": re.compile(r"(?i)\b(?:puskesmas|klinik|rumkit|instalasi[ \t]+gizi)\b" + _FOLLOW),
}
_WORD = re.compile(r"[A-Za-z][A-Za-z'\-]*")


def document_frequency(corpus) -> Counter:
    df: Counter = Counter()
    for chunk_ids in corpus.by_doc.values():
        words = set()
        for cid in chunk_ids:
            words.update(w.lower() for w in _WORD.findall(corpus.chunks[cid].text))
        df.update(words)
    return df


def min_df(phrase: str, df: Counter) -> int | None:
    values = [df[w.lower()] for w in _WORD.findall(phrase) if len(w) >= 3]
    return min(values) if values else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--root", default=".")
    parser.add_argument("--max-df", type=int, default=60)
    args = parser.parse_args()

    cfg = load_config(args.config, args.root)
    corpus = load_corpus(cfg.paths.corpus_dir)
    masker = IdentifierMasker(load_identifier_list(cfg.paths.local_identifiers), cfg.placeholder)
    texts, _ = masker.mask_all(corpus.texts())
    corpus = corpus.with_texts(texts)
    df = document_frequency(corpus)

    hits: dict[tuple[str, str], dict] = {}
    docs_of: dict[tuple[str, str], set] = defaultdict(set)

    def record(pattern: str, phrase: str, doc_id: str) -> None:
        phrase = " ".join(phrase.split())
        m = min_df(phrase, df)
        if m is None or m > args.max_df:
            return
        key = (pattern, phrase.lower())
        entry = hits.setdefault(key, {"pattern": pattern, "phrase": phrase, "n": 0, "min_df": m})
        entry["n"] += 1
        docs_of[key].add(doc_id)

    for chunk in corpus.chunks:
        for name, pattern in PATTERNS.items():
            for match in pattern.finditer(chunk.text):
                record(name, match.group(0), chunk.doc_id)

    # Text in the corpus that the dataset authors replaced by the marker.
    items, _ = resolve_documents(load_dataset(cfg.paths.dataset), corpus)
    gold = assign_gold(items, corpus)
    for item in items:
        if cfg.placeholder not in item.context or gold[item.qid].chunk_id is None:
            continue
        a = item.context.split()
        b = corpus.chunks[gold[item.qid].chunk_id].text.split()
        for op, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            segment = " ".join(b[j1:j2])
            if op == "replace" and cfg.placeholder in " ".join(a[i1:i2]) and segment:
                record("dataset_alignment", segment, item.doc_id)

    rows = sorted(hits.values(), key=lambda r: (r["min_df"], r["pattern"], -r["n"]))
    out = Path(cfg.output("validation", "identifier_candidates.csv"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["pattern", "phrase", "occurrences", "documents", "min_df", "is_identifier"]
        )
        for r in rows:
            key = (r["pattern"], r["phrase"].lower())
            writer.writerow([r["pattern"], r["phrase"], r["n"], len(docs_of[key]), r["min_df"], ""])

    per_pattern = Counter(r["pattern"] for r in rows)
    print(f"candidates written: {len(rows)} unique phrases -> {out}")
    for name in [*PATTERNS, "dataset_alignment"]:
        print(f"  {name}: {per_pattern.get(name, 0)}")
    print("  by min_df: " + ", ".join(
        f"<= {t}: {sum(r['min_df'] <= t for r in rows)}" for t in (3, 10, 30, args.max_df)
    ))


if __name__ == "__main__":
    main()
