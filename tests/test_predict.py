import math

import pytest

from predict import reasons_for, verdict_for

NAN = math.nan
BAND = [0.2, 0.5]


@pytest.mark.parametrize("overall, verdict", [
    (0.9, "likely_ai"),
    (0.51, "likely_ai"),
    (0.5, "unsure"),
    (0.3, "unsure"),
    (0.2, "unsure"),
    (0.19, "likely_human"),
])
def test_verdict_uses_the_unsure_band(overall, verdict):
    assert verdict_for(overall, BAND) == verdict


def test_reasons_come_in_order_when_true():
    assert reasons_for(0.7, 0.9, 0.7, True) == [
        "Synthetic sounding voice",
        "AI generated visuals",
        "Creator disclosed AI content",
        "Upload patterns common in AI channels",
    ]


def test_no_reasons_below_cutoff_or_when_missing():
    assert reasons_for(0.69, 0.69, 0.69, False) == []
    assert reasons_for(NAN, NAN, 0.1, False) == []



def test_score_row_gives_the_thumbnail_its_own_score(monkeypatch, tmp_path):
    from datetime import datetime, timezone

    import numpy as np

    import predict

    class Probe:
        def __init__(self, p):
            self.p = p

        def predict_proba(self, X):
            return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])

    config = {"METADATA_FEATURES": ["title_len"], "stack_full": ["metadata", "visuals", "voice"],
              "stack_no_voice": ["metadata", "visuals"],
              "fill_values": {"metadata": 0.5, "visuals": 0.5, "voice": 0.5},
              "unsure_band": [0.4, 0.6], "model_version": "v", "voice_model_id": "x",
              "voice_fake_label": "fake"}
    models = {"config": config, "metadata": Probe(0.2), "visuals": Probe(0.3),
              "thumbnail": Probe(0.9), "stacker_full": Probe(0.1), "stacker_no_voice": Probe(0.1)}
    monkeypatch.setattr(predict, "load_models", lambda: models)
    monkeypatch.setattr(predict, "visual_score", lambda paths, probe: probe.p if paths[0] else float("nan"))
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    row = {"video_id": "v1", "title": "t"}

    with_thumb = predict.score_row(row, [tmp_path / "f.jpg"], None, now, tmp_path / "t.jpg")
    assert with_thumb["thumbnail"] == 0.9
    assert with_thumb["overall"] == 0.1          # the thumbnail does not move the overall score
    assert predict.score_row(row, [tmp_path / "f.jpg"], None, now)["thumbnail"] is None
    models["thumbnail"] = None                    # models trained before the thumbnail model
    assert predict.score_row(row, [tmp_path / "f.jpg"], None, now, tmp_path / "t.jpg")["thumbnail"] is None
