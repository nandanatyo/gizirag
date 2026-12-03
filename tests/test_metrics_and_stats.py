"""Metrics and statistics must reproduce the manual examples of Subbab 4.4 and 4.5."""

import numpy as np
import pytest

from gizirag import stats
from gizirag.metrics import (
    answer_coverage,
    exact_match,
    random_recall_at_k,
    random_reciprocal_rank,
    recall_at_k,
    reciprocal_rank,
    token_f1,
)
from gizirag.ranking import build_result, question_rng

RR_SPARSE = [1.00, 0.50, 1.00, 0.33, 1.00, 0.50]  # Tabel 4.12
RR_DENSE = [0.50, 0.50, 1.00, 0.25, 0.50, 0.33]


def test_mrr_example():
    ranks = [1, 3, 7]
    assert np.mean([reciprocal_rank(r) for r in ranks]) == pytest.approx(0.4921, abs=1e-4)
    assert [recall_at_k(r, 3) for r in ranks] == [1.0, 1.0, 0.0]


def test_random_baseline_for_median_document():
    assert random_recall_at_k(3, 109) == pytest.approx(0.0275, abs=1e-4)
    assert random_reciprocal_rank(109) == pytest.approx(0.0484, abs=1e-4)


def test_exact_match_and_f1_example():
    reference, prediction = (
        "Tinggi protein, rendah garam",
        "Diet tinggi protein dan rendah garam",
    )
    assert exact_match(prediction, reference) == 0.0
    assert token_f1(prediction, reference) == pytest.approx(0.8)
    assert exact_match("Tinggi  protein, rendah garam.", reference) == 1.0


def test_answer_coverage():
    assert answer_coverage(["a", "b", "b", "c"], [["a"], ["b", "x"]]) == pytest.approx(0.75)


def test_ties_are_broken_reproducibly():
    scores = np.array([0.0, 2.0, 0.0, 0.0, 2.0])
    first = build_result(7, "bm25", [10, 11, 12, 13, 14], scores, 12, question_rng(42, 7))
    second = build_result(7, "bm25", [10, 11, 12, 13, 14], scores, 12, question_rng(42, 7))
    assert first.chunk_ids == second.chunk_ids
    assert set(first.chunk_ids[:2]) == {11, 14}
    assert first.gold_ties == 2 and first.gold_score == 0.0


def test_exact_randomization_test_example():
    result = stats.paired_randomization_test(RR_SPARSE, RR_DENSE)
    assert result.method == "exact"
    assert result.mean_difference == pytest.approx(0.2083, abs=1e-4)
    assert result.p_value == pytest.approx(0.125)


def test_paired_t_test_example():
    t = stats.paired_t_test(RR_SPARSE, RR_DENSE)
    assert t["t"] == pytest.approx(2.1764, abs=1e-3)
    assert t["p_value"] == pytest.approx(0.0815, abs=1e-3)


def test_monte_carlo_randomization_agrees_with_t_test_on_large_samples():
    rng = np.random.default_rng(0)
    x = rng.normal(0.30, 0.2, 500)
    y = x - rng.normal(0.02, 0.1, 500)
    mc = stats.paired_randomization_test(x, y, n_permutations=5000, seed=1)
    assert mc.method.startswith("monte_carlo")
    assert mc.p_value == pytest.approx(stats.paired_t_test(x, y)["p_value"], abs=0.01)


def test_mcnemar_example():
    a = np.array([True] * 12 + [False] * 5 + [True] * 30)
    b = np.array([False] * 12 + [True] * 5 + [True] * 30)
    exact = stats.mcnemar_test(a, b)
    assert (exact.b, exact.c, exact.exact) == (12, 5, True)
    assert exact.p_value == pytest.approx(0.1435, abs=1e-4)
    chi2 = stats.mcnemar_test(a, b, exact_below=0)
    assert chi2.statistic == pytest.approx(2.1176, abs=1e-4)
    assert chi2.p_value == pytest.approx(0.1456, abs=1e-4)


def test_holm_example():
    adjusted = stats.holm({"a": 0.010, "b": 0.030, "c": 0.040})
    assert [adjusted[k]["reject"] for k in "abc"] == [True, False, False]
    assert adjusted["a"]["p_holm"] == pytest.approx(0.03)


def test_power_and_design_effect():
    assert stats.minimum_detectable_dz(911) == pytest.approx(0.0928, abs=1e-4)
    n_eff = stats.effective_sample_size(911, 911 / 120, 0.1)
    assert n_eff == pytest.approx(549.1, abs=0.1)
    assert stats.minimum_detectable_dz(n_eff) == pytest.approx(0.1196, abs=1e-4)


def test_icc_detects_clustered_values():
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(60), 8).astype(str)
    effects = rng.normal(0, 1, 60)
    clustered = np.repeat(effects, 8) + rng.normal(0, 1, 480)
    assert 0.3 < stats.icc1(clustered, clusters) < 0.7
    assert abs(stats.icc1(rng.normal(0, 1, 480), clusters)) < 0.1


def test_cluster_bootstrap_contains_true_mean():
    rng = np.random.default_rng(3)
    clusters = np.repeat(np.arange(120), 8).astype(str)
    diff = np.repeat(rng.normal(0.05, 0.1, 120), 8) + rng.normal(0, 0.2, 960)
    low, high = stats.cluster_bootstrap_ci(diff, clusters, n_boot=2000, seed=0)
    assert low < diff.mean() < high
