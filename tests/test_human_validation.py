"""J6 blind sheet and agreement, on synthetic items only."""

import csv

import numpy as np
import pytest

from gizirag.data import QAItem
from gizirag.judge.human_validation import agreement, make_blind_sheet, quadratic_kappa


def _items_and_answers():
    items, answers = {}, []
    for qid in range(12):
        qtype = "tipe_a" if qid % 2 else "tipe_b"
        items[qid] = QAItem(qid, "doc", 1, 0, f"pertanyaan {qid} ≥", "acuan", "ctx", qtype)
        for scenario in ("S0", "S1", "S2", "S3"):
            key = f"{qid}|{scenario}|k3|r0"
            answers.append({"qid": qid, "scenario": scenario, "repeat": 0, "key": key,
                            "answer": f"prediksi {qid}"})
    return items, answers


def _fill(sheet, scores):
    with open(sheet, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for row, score in zip(rows, scores, strict=True):
        row["skor_1_5"] = score
    # Spreadsheet programs save "CSV UTF-8" with a byte order mark.
    with open(sheet, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def test_blind_sheet_hides_scenario_and_stratifies(tmp_path):
    items, answers = _items_and_answers()
    sheet, key = tmp_path / "sheet.csv", tmp_path / "key.csv"
    assert make_blind_sheet(answers, items, 3, 0, sheet, key) == 6
    raw = sheet.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    assert "S1" not in text and "S2" not in text and "≥" in text
    with open(key, encoding="utf-8-sig") as f:
        keys = [row["key"] for row in csv.DictReader(f)]
    assert {k.split("|")[1] for k in keys} <= {"S1", "S2"}
    qtypes = [items[int(k.split("|")[0])].qtype for k in keys]
    assert qtypes.count("tipe_a") == 3 and qtypes.count("tipe_b") == 3


def test_agreement_reads_filled_sheet_and_rejects_bad_scores(tmp_path):
    items, answers = _items_and_answers()
    sheet, key = tmp_path / "sheet.csv", tmp_path / "key.csv"
    make_blind_sheet(answers, items, 3, 0, sheet, key)
    with open(key, encoding="utf-8-sig") as f:
        keys = [row["key"] for row in csv.DictReader(f)]
    judge = {k: s for k, s in zip(keys, [1, 2, 3, 4, 5, 3], strict=True)}
    _fill(sheet, ["1", "2", "3", "4", "5", ""])
    result = agreement(sheet, key, judge, n_boot=200)
    assert result["n"] == 5
    assert result["spearman"] == pytest.approx(1.0)
    assert result["exact_agreement"] == pytest.approx(1.0)
    assert result["within_one_agreement"] == pytest.approx(1.0)
    assert result["kappa_quadratic"] == pytest.approx(1.0)
    with open(sheet, encoding="utf-8-sig") as f:
        first_item = next(csv.DictReader(f))["item"]
    reduced = agreement(sheet, key, judge, n_boot=200, exclude={first_item})
    assert reduced["n"] == 4
    assert reduced["excluded"] == [first_item]
    _fill(sheet, ["1", "2", "3", "4", "6", ""])
    with pytest.raises(ValueError, match="1 to 5"):
        agreement(sheet, key, judge, n_boot=200)


def test_quadratic_kappa_matches_hand_calculation():
    a = np.array([1, 2, 3, 4, 5, 5])
    b = np.array([1, 2, 3, 5, 5, 4])
    # Two one-point disagreements on a 5-point scale (weight 1/16 each); the expected
    # disagreement comes from the identical margins of both raters.
    observed = 2 * (1 / 16) / 6
    margins = np.array([1, 1, 1, 1, 2]) / 6
    grid = np.arange(5)
    weights = (grid[:, None] - grid[None, :]) ** 2 / 16
    expected = (weights * np.outer(margins, margins)).sum()
    assert quadratic_kappa(a, b) == pytest.approx(1 - observed / expected)
    assert quadratic_kappa(a, a) == pytest.approx(1.0)
