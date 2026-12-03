"""Blind human validation of the LLM judge (J6).

``make_blind_sheet`` draws a stratified sample of generated answers, shuffles it and
hides the scenario, so the rater cannot tell which retrieval method produced an answer.
The hidden mapping is written to a separate file and only used afterwards by
``agreement`` to correlate the human scores with the judge scores. Both CSV files carry a
UTF-8 byte order mark so that spreadsheet programs show non-ASCII characters correctly;
reading accepts files with or without it.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

import numpy as np
from scipy import stats

from ..data import QAItem


def make_blind_sheet(
    answers: Sequence[Mapping],
    items: Mapping[int, QAItem],
    per_type: int,
    seed: int,
    sheet_path: Path,
    key_path: Path,
    scenarios: Sequence[str] = ("S1", "S2"),
) -> int:
    rng = np.random.default_rng(seed)
    by_type: dict[str, list[Mapping]] = defaultdict(list)
    for a in answers:
        if a["scenario"] in scenarios and a["repeat"] == 0:
            by_type[items[a["qid"]].qtype].append(a)
    sample: list[Mapping] = []
    for qtype in sorted(by_type):
        pool = by_type[qtype]
        idx = rng.choice(len(pool), size=min(per_type, len(pool)), replace=False)
        sample.extend(pool[i] for i in idx)
    rng.shuffle(sample)

    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        open(sheet_path, "w", newline="", encoding="utf-8-sig") as f_sheet,
        open(key_path, "w", newline="", encoding="utf-8-sig") as f_key,
    ):
        sheet = csv.writer(f_sheet)
        key = csv.writer(f_key)
        sheet.writerow(["item", "pertanyaan", "jawaban_acuan", "jawaban_prediksi", "skor_1_5"])
        key.writerow(["item", "key"])
        for n, answer in enumerate(sample, start=1):
            item = items[answer["qid"]]
            code = f"V{n:03d}"
            sheet.writerow([code, item.question, item.answer, answer["answer"], ""])
            key.writerow([code, answer["key"]])
    return len(sample)


def quadratic_kappa(a: np.ndarray, b: np.ndarray, levels: int = 5) -> float:
    """Cohen's kappa with quadratic weights for two raters on a 1..levels scale."""
    observed = np.zeros((levels, levels))
    for x, y in zip(a, b, strict=True):
        observed[x - 1, y - 1] += 1
    observed /= observed.sum()
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0))
    grid = np.arange(levels)
    weights = (grid[:, None] - grid[None, :]) ** 2 / (levels - 1) ** 2
    denominator = (weights * expected).sum()
    return float(1 - (weights * observed).sum() / denominator) if denominator > 0 else 1.0


def agreement(
    sheet_path: Path,
    key_path: Path,
    judge_scores: Mapping[str, int | None],
    n_boot: int = 10_000,
    seed: int = 0,
    exclude: Collection[str] = (),
) -> dict[str, float | int | list[str]]:
    """Agreement between human and judge scores on the blind sheet.

    Reports Spearman's rho with a bootstrap 95% CI (the J6 measure of Bab 4), plus exact and
    within-one-point agreement, quadratic weighted kappa and both means. Items listed in
    ``exclude`` (sheet codes such as ``V006``) are left out, for example when the rater could
    not see part of an item.
    """
    with open(key_path, encoding="utf-8-sig") as f:
        code_to_key = {row["item"]: row["key"] for row in csv.DictReader(f)}
    human, judge = [], []
    with open(sheet_path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["item"] in exclude:
                continue
            score = row["skor_1_5"].strip()
            j = judge_scores.get(code_to_key[row["item"]])
            if score and j is not None:
                value = int(score)
                if not 1 <= value <= 5:
                    raise ValueError(f"{row['item']}: skor_1_5 must be 1 to 5, got {score!r}")
                human.append(value)
                judge.append(int(j))
    if len(human) < 3:
        raise ValueError(f"Only {len(human)} scored items in {sheet_path}; fill skor_1_5 first")
    h, j = np.array(human), np.array(judge)
    rho = stats.spearmanr(h, j).statistic
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(h), len(h))
        if np.unique(h[idx]).size > 1 and np.unique(j[idx]).size > 1:
            boots.append(stats.spearmanr(h[idx], j[idx]).statistic)
    low, high = np.percentile(boots, [2.5, 97.5])
    return {
        "n": int(len(h)),
        "excluded": sorted(exclude),
        "spearman": float(rho),
        "ci_low": float(low),
        "ci_high": float(high),
        "exact_agreement": float(np.mean(h == j)),
        "within_one_agreement": float(np.mean(np.abs(h - j) <= 1)),
        "kappa_quadratic": quadratic_kappa(h, j),
        "mean_human": float(h.mean()),
        "mean_judge": float(j.mean()),
    }
