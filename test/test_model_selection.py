import numpy as np
import pandas as pd
import pytest

from src.model_selection import evaluate_on_test, select_threshold, threshold_table


def test_threshold_table_covers_the_range():
    y = np.array([0, 0, 1, 1])
    probs = np.array([0.1, 0.4, 0.6, 0.9])

    table = threshold_table(y, probs)

    assert table["threshold"].iloc[0] == pytest.approx(0.20)
    assert table["threshold"].iloc[-1] == pytest.approx(0.80)
    assert len(table) == 61


def test_threshold_table_values():
    y = np.array([0, 0, 1, 1])
    probs = np.array([0.1, 0.4, 0.6, 0.9])

    row = threshold_table(y, probs).set_index("threshold").loc[0.5]

    # 0.6 and 0.9 are predicted churn -> both correct
    assert row["precision"] == pytest.approx(1.0)
    assert row["recall"] == pytest.approx(1.0)


def test_select_threshold_prefers_recall_among_best_f1():
    table = pd.DataFrame(
        {
            "threshold": [0.40, 0.45, 0.50, 0.55],
            "precision": [0.40, 0.50, 0.60, 0.70],
            "recall": [0.90, 0.80, 0.70, 0.40],
            "f1": [0.55, 0.62, 0.65, 0.51],
        }
    )

    # top 2 by F1 are 0.50 and 0.45; 0.45 has the higher recall
    assert select_threshold(table, top_n=2) == pytest.approx(0.45)
    # with top 1 only the best F1 is left
    assert select_threshold(table, top_n=1) == pytest.approx(0.50)


def test_metrics_include_roc_auc_and_confusion_matrix():
    y = np.array([0, 0, 1, 1])
    probs = np.array([0.1, 0.6, 0.4, 0.9])

    result = evaluate_on_test(y, probs, threshold=0.5)

    assert result["roc_auc"] == pytest.approx(0.75)
    assert result["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
