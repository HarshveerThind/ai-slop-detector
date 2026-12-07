import math

import numpy as np

from train import binary_metrics, own_threshold_metrics


def test_rows_with_unknown_labels_or_scores_are_left_out():
    y = [0, 1, np.nan, 1, 0, None]
    scores = [0.1, 0.9, 0.8, np.nan, 0.3, 0.2]
    m = own_threshold_metrics(np.array(y, dtype=float), scores)
    assert m["rows"] == 3 and m["positives"] == 1
    assert m["roc_auc"] == 1.0


def test_one_class_has_no_auc():
    m = binary_metrics([0, 0, 0], [0.1, 0.6, 0.2], 0.5)
    assert m["roc_auc"] is None and m["confusion_matrix"]["fp"] == 1
    assert not math.isnan(m["precision"])
