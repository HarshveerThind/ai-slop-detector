"""Trains the visuals and thumbnail models on public images plus our own YouTube
videos, so they learn what AI and real YouTube images actually look like.

Run from the repo root, after visual_probe.py build and some bulk collection:
    python src/image_probes.py

Both are logistic regressions on CLIP embeddings, like visual_probe.py, but they
also learn from the train split videos that bulk_collect.py downloaded:
- visuals: the 3 auto frames. AI slop Shorts are 1, real channels' Shorts are 0.
- thumbnail: the thumbnail. Public AI images and AI slop thumbnails are 1, real
  YouTube thumbnails from before AI tools (YouTube-8M) and real channels'
  thumbnails are 0. It is shown on its own and is not part of the overall score.

Our own videos are split into folds by channel. Each fold is scored by a model
that never saw that fold's channels, and those out of fold visuals scores are
what train.py gives the stacker, so it never learns from a score a model made on
its own training data. Hand labeled videos are never trained on: they are the
check, with their ai_visuals and ai_thumbnail labels.

Writes models/visual_probe.joblib, models/thumbnail_probe.joblib,
data/features/visual_oof.parquet and reports/image_probes_eval.json.
"""

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from config import FEATURE_DIR, MODEL_DIR, REPORT_DIR
from features import (
    EMBEDDING_COLUMNS, FRAME_COLUMNS, embed_images, load_images, load_train_rows, stored_path,
)
from visual_probe import load_external, new_probe

CLIP_CACHE = FEATURE_DIR / "clip_images.parquet"
VISUAL_OOF = FEATURE_DIR / "visual_oof.parquet"
VISUAL_PROBE = MODEL_DIR / "visual_probe.joblib"
THUMBNAIL_PROBE = MODEL_DIR / "thumbnail_probe.joblib"
IMAGE_KINDS = {"frame1": "frame1_path", "frame2": "frame2_path", "frame3": "frame3_path",
               "thumb": "thumb_path"}
C = 10                 # best on held out generators in visual_probe.py
N_FOLDS = 5
# how much our own videos weigh against the public images, as a share of the
# public images' total weight. 0 is the old public only model
SHARES = [0.0, 0.25, 1.0]
BULK = ("slop_shorts", "yt8m_real")


# ---------- our images ----------

def clip_cache(rows: list[dict]) -> pd.DataFrame:
    """CLIP embedding of every frame and thumbnail of these rows, one row per
    image. Only images missing from the cache are embedded."""
    cached = pd.read_parquet(CLIP_CACHE) if CLIP_CACHE.exists() else None
    have = set(zip(cached["video_id"], cached["kind"])) if cached is not None else set()
    todo = [(r["video_id"], kind, stored_path(r[column])) for r in rows
            for kind, column in IMAGE_KINDS.items() if (r["video_id"], kind) not in have]
    new = []
    for i in range(0, len(todo), 256):
        batch = todo[i:i + 256]
        for video_id, kind, path in batch:
            images = load_images([path])
            if images:
                new.append({"video_id": video_id, "kind": kind,
                            **dict(zip(EMBEDDING_COLUMNS, embed_images(images)[0]))})
    if new or cached is None:
        frame = pd.DataFrame(new, columns=["video_id", "kind", *EMBEDDING_COLUMNS])
        cached = frame if cached is None else pd.concat([cached, frame], ignore_index=True)
        FEATURE_DIR.mkdir(parents=True, exist_ok=True)
        cached.to_parquet(CLIP_CACHE, index=False)
    return cached


def our_images() -> pd.DataFrame:
    """Every train split image with its video's labels, source and channel."""
    rows = load_train_rows()
    meta = pd.DataFrame(rows)[["video_id", "channel_id", "source", "label",
                               "ai_visuals", "ai_thumbnail"]]
    return clip_cache(rows).merge(meta, on="video_id")


# ---------- public images ----------

def public_thumbnails(external: pd.DataFrame) -> pd.DataFrame:
    """Public images for the thumbnail model: every AI image, real photos, and
    the real YouTube-8M thumbnails. visual_probe.py stored each YouTube-8M video
    as its frames then, when it existed, the full size thumbnail last, so a
    video with 4 images has its thumbnail as the 4th."""
    youtube = external["subset"] == "YouTube"
    position = external[youtube].groupby("video_id").cumcount()
    count = external[youtube].groupby("video_id")["video_id"].transform("size")
    thumbnail = pd.Series(False, index=external.index)
    thumbnail[youtube] = (position == 3) & (count == 4)
    return external[~youtube | thumbnail]


# ---------- training ----------

def fit(public: pd.DataFrame, ours: pd.DataFrame, target: str, share: float):
    """A probe on the public images plus ours, ours weighted to `share` of the
    public images' total weight."""
    X = pd.concat([public[EMBEDDING_COLUMNS], ours[EMBEDDING_COLUMNS]], ignore_index=True)
    y = np.concatenate([public["label"].to_numpy(), ours[target].to_numpy()]).astype(int)
    weights = np.ones(len(X))
    if share > 0 and len(ours):
        weights[len(public):] = share * len(public) / len(ours)
    else:
        X, y, weights = X.iloc[:len(public)], y[:len(public)], weights[:len(public)]
    return new_probe(C).fit(X, y, sample_weight=weights)


def video_scores(probe, images: pd.DataFrame) -> pd.Series:
    """Mean probe score per video over its images, like features.visual_score."""
    scores = probe.predict_proba(images[EMBEDDING_COLUMNS])[:, 1]
    return pd.Series(scores, index=images.index).groupby(images["video_id"]).mean()


def auc(labels: pd.Series, scores: pd.Series) -> float | None:
    both = pd.concat([labels, scores], axis=1, join="inner").dropna()
    if both.iloc[:, 0].nunique() < 2:
        return None
    return float(roc_auc_score(both.iloc[:, 0].astype(int), both.iloc[:, 1]))


def cross_fit(public: pd.DataFrame, train_images: pd.DataFrame, check_images: pd.DataFrame,
              target: str, share: float) -> tuple[pd.Series, pd.Series]:
    """Out of fold scores for our bulk videos, and the hand labeled videos scored
    by the average of the fold models, none of which saw them."""
    folds = GroupKFold(n_splits=N_FOLDS).split(train_images, groups=train_images["channel_id"])
    oof, check = [], []
    for fit_idx, score_idx in folds:
        probe = fit(public, train_images.iloc[fit_idx], target, share)
        oof.append(video_scores(probe, train_images.iloc[score_idx]))
        check.append(video_scores(probe, check_images))
    return pd.concat(oof), pd.concat(check, axis=1).mean(axis=1)


def train_one(name: str, public: pd.DataFrame, images: pd.DataFrame, kinds: list[str],
              target: str, check_target: str) -> tuple[object, dict, pd.Series]:
    images = images[images["kind"].isin(kinds)]
    bulk = images[images["source"].isin(BULK) & images[target].notna()].reset_index(drop=True)
    hand = images[images["source"] == "hand"].reset_index(drop=True)
    bulk_labels = bulk.groupby("video_id")[target].first()
    hand_labels = hand.groupby("video_id")[check_target].first()
    print(f"\n{name}: {len(public)} public images, {bulk['video_id'].nunique()} bulk videos "
          f"({len(bulk)} images), {hand['video_id'].nunique()} hand labeled videos to check on")

    results, oof_by_share = {}, {}
    for share in SHARES:
        oof, check = cross_fit(public, bulk, hand, target, share)
        results[share] = {"bulk_oof_auc": auc(bulk_labels, oof), "hand_auc": auc(hand_labels, check)}
        oof_by_share[share] = oof
        print(f"  our videos at {share:>4} of the weight: bulk AUC "
              f"{results[share]['bulk_oof_auc']}, hand labeled AUC {results[share]['hand_auc']}")

    # picked on the hand labeled videos, which are closest to real use, with the
    # bulk out of fold AUC breaking ties
    best = max(SHARES, key=lambda s: ((results[s]["hand_auc"] or 0), (results[s]["bulk_oof_auc"] or 0)))
    probe = fit(public, bulk, target, best)
    print(f"  picked {best}")
    return probe, {"share_results": {str(k): v for k, v in results.items()}, "best_share": best,
                   "bulk_videos": int(bulk["video_id"].nunique()),
                   "hand_videos": int(hand["video_id"].nunique())}, oof_by_share[best]


def main() -> None:
    external = load_external()
    images = our_images()
    frames = ["frame1", "frame2", "frame3"]

    visual_probe, visual_report, visual_oof = train_one(
        "visuals", external, images, frames, "ai_visuals", "ai_visuals")
    thumb_probe, thumb_report, _ = train_one(
        "thumbnail", public_thumbnails(external), images, ["thumb"], "label", "ai_thumbnail")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(visual_probe, VISUAL_PROBE)
    joblib.dump(thumb_probe, THUMBNAIL_PROBE)
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    visual_oof.rename("visuals").rename_axis("video_id").reset_index().to_parquet(VISUAL_OOF, index=False)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "image_probes_eval.json").write_text(json.dumps({
        "created_at": datetime.now(timezone.utc).isoformat(),
        "c": C,
        "visuals": visual_report,
        "thumbnail": thumb_report,
    }, indent=2))
    print(f"\nSaved {VISUAL_PROBE.name}, {THUMBNAIL_PROBE.name}, {VISUAL_OOF.name} "
          "and reports/image_probes_eval.json")


if __name__ == "__main__":
    main()
