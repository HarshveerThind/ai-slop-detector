"""Scores one video. The API calls score_video, evaluate.py calls score_row
directly on stored data, so both go through exactly the same code."""

import json
import math
import tempfile
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from collect import fetch_for_scoring
from config import MODEL_DIR, SAMPLE_RATE
from features import (
    FRAME_COLUMNS, VOICE_WINDOW_SECONDS, _load_clip, _load_voice_pipeline, metadata_features,
    release_free_memory, stack_inputs, stored_path, visual_score, voice_score,
)

REASON_CUTOFF = 0.7


@lru_cache(maxsize=1)
def load_models() -> dict:
    return {
        "config": json.loads((MODEL_DIR / "config.json").read_text()),
        "metadata": joblib.load(MODEL_DIR / "metadata_lgbm.joblib"),
        "visuals": joblib.load(MODEL_DIR / "visual_probe.joblib"),
        "thumbnail": load_thumbnail_probe(),
        "stacker_full": joblib.load(MODEL_DIR / "stacker_full.joblib"),
        "stacker_no_voice": joblib.load(MODEL_DIR / "stacker_no_voice.joblib"),
    }


def load_thumbnail_probe():
    """The thumbnail model, or None for models trained before it existed."""
    config = json.loads((MODEL_DIR / "config.json").read_text())
    name = config.get("thumbnail_model")
    if name and (MODEL_DIR / name).exists():
        return joblib.load(MODEL_DIR / name)
    return None


def warm_up() -> None:
    """Loads everything and runs each model once, so the first real request does
    not pay for the one time setup. On a small CPU server that first run alone
    took about a minute, past CloudFront's 60 second limit."""
    import numpy as np
    import torch
    from PIL import Image

    config = load_models()["config"]
    model, preprocess, device = _load_clip()
    with torch.no_grad():
        model.encode_image(preprocess(Image.new("RGB", (480, 360))).unsqueeze(0).to(device))
    pipe = _load_voice_pipeline(config["voice_model_id"])
    noise = np.random.default_rng(0).normal(0, 0.01, SAMPLE_RATE * VOICE_WINDOW_SECONDS)
    pipe({"raw": noise.astype(np.float32), "sampling_rate": SAMPLE_RATE}, top_k=None)
    release_free_memory()


def model_version() -> str:
    return load_models()["config"]["model_version"]


def _rounded(score: float) -> float | None:
    return None if math.isnan(score) else round(score, 4)


def verdict_for(overall: float, unsure_band: list[float]) -> str:
    if overall > unsure_band[1]:
        return "likely_ai"
    if overall < unsure_band[0]:
        return "likely_human"
    return "unsure"


def reasons_for(voice: float, visuals: float, metadata: float, disclosed: bool) -> list[str]:
    """NaN compares False, so a missing sub-score never gives a reason."""
    reasons = []
    if voice >= REASON_CUTOFF:
        reasons.append("Synthetic sounding voice")
    if visuals >= REASON_CUTOFF:
        reasons.append("AI generated visuals")
    if disclosed:
        reasons.append("Creator disclosed AI content")
    if metadata >= REASON_CUTOFF:
        reasons.append("Upload patterns common in AI channels")
    return reasons


def score_row(row: dict, frame_paths: list[Path], wav_path: Path | None, now: datetime,
              thumb_path: Path | None = None) -> dict:
    """The serving path. Turns raw metadata, the 3 auto frames and audio into the
    result. The thumbnail gets its own score, which is not part of the overall."""
    models = load_models()
    config = models["config"]

    features = metadata_features(row, now)
    metadata_X = pd.DataFrame([features])[config["METADATA_FEATURES"]]
    metadata = float(models["metadata"].predict_proba(metadata_X)[0, 1])

    visuals = visual_score(frame_paths, models["visuals"])

    voice = math.nan
    if wav_path is not None:
        voice = voice_score(wav_path, config["voice_model_id"], config["voice_fake_label"])

    audio_used = not math.isnan(voice)
    stacker = models["stacker_full"] if audio_used else models["stacker_no_voice"]
    columns = config["stack_full"] if audio_used else config["stack_no_voice"]
    scores = {"metadata": metadata, "visuals": visuals, "voice": voice}
    stack_X = stack_inputs(pd.DataFrame([{
        c: config["fill_values"][c] if math.isnan(scores[c]) else scores[c] for c in columns
    }])[columns])
    overall = float(stacker.predict_proba(stack_X)[0, 1])

    thumbnail = math.nan
    if models["thumbnail"] is not None and thumb_path is not None:
        thumbnail = visual_score([thumb_path], models["thumbnail"])

    return {
        "video_id": row["video_id"],
        "overall": round(overall, 4),
        "verdict": verdict_for(overall, config["unsure_band"]),
        "voice": _rounded(voice),
        "visuals": _rounded(visuals),
        "metadata": _rounded(metadata),
        "thumbnail": _rounded(thumbnail),
        "reasons": reasons_for(voice, visuals, metadata, row.get("disclosure_flag") == 1),
        "audio_used": audio_used,
        "model_version": config["model_version"],
    }


def score_video(video_id: str, audio_path: Path | None) -> dict:
    """Fetches what is needed for one live video and scores it."""
    with tempfile.TemporaryDirectory() as tmp:
        row = fetch_for_scoring(video_id, Path(tmp))
        frame_paths = [stored_path(row[c]) for c in FRAME_COLUMNS]
        return score_row(row, frame_paths, audio_path, datetime.now(timezone.utc),
                         stored_path(row.get("thumb_path")))
