"""Design effect and document-average check for the J7 answer metrics (synthetic data)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gizirag.config import StatisticsConfig
from gizirag.pipeline import _answer_robustness


def _workspace():
    cfg = SimpleNamespace(statistics=StatisticsConfig(permutations=2000, bootstrap=500), seed=0)
    return SimpleNamespace(cfg=cfg)


def test_robustness_reports_design_effect_and_document_average():
    rng = np.random.default_rng(1)
    docs = np.repeat([f"d{i}" for i in range(30)], 6)
    doc_effect = np.repeat(rng.normal(0, 1, 30), 6)
    a = pd.DataFrame({"f1": 0.5 + doc_effect + rng.normal(0, 0.3, docs.size)})
    b = pd.DataFrame({"f1": a["f1"] - 0.4 - 0.5 * doc_effect + rng.normal(0, 0.3, docs.size)})
    a["judge"], b["judge"] = 3.0, 3.0

    result = _answer_robustness(a, b, docs, ["f1", "judge"], _workspace())

    design = result["design_effect"]["f1"]
    assert design["mean_cluster_size"] == pytest.approx(6.0)
    assert design["icc"] > 0.3
    assert design["n_effective"] < docs.size
    doc_avg = result["document_average"]["f1"]
    assert doc_avg["n"] == 30
    assert doc_avg["difference"] == pytest.approx(0.4, abs=0.15)
    assert doc_avg["reject_h0"]
    assert set(result["document_average"]) == {"f1", "judge"}
    assert not result["document_average"]["judge"]["reject_h0"]


def test_robustness_skips_metric_without_scores():
    docs = np.array(["d1", "d1", "d2", "d2"])
    a = pd.DataFrame({"f1": [0.1, 0.2, 0.3, 0.4], "faithfulness": np.nan})
    b = pd.DataFrame({"f1": [0.2, 0.2, 0.3, 0.6], "faithfulness": np.nan})
    result = _answer_robustness(a, b, docs, ["f1", "faithfulness"], _workspace())
    assert list(result["design_effect"]) == ["f1"]
    assert list(result["document_average"]) == ["f1"]
