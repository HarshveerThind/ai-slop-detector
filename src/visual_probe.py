"""Trains a visuals model on a large public set of AI and real images
(Community Forensics), instead of only our own videos.

Run from the repo root:
    python src/visual_probe.py build   # download, make look like YouTube images, embed
    python src/visual_probe.py train   # train, then test on our train split videos

build keeps one small embedding file per source file and deletes each download
once it is embedded, so it can be stopped and rerun without starting over.

Data:
- Community Forensics (Park and Owens, CVPR 2025), AI images and real photos.
  The commercial-model images are CC BY 4.0, the rest CC BY-NC-SA 4.0,
  non-commercial use only.
- Real YouTube frames and thumbnails from videos in YouTube-8M (Google, 2016-2018),
  from before AI video tools existed. Without these the model learns "not a
  natural photo" instead of "AI", and flags real thumbnails and gameplay as AI.
- Frames from AI video generators (Veo 3.1, Kling, Sora 2, Hailuo, Seedance, Wan,
  Vidu) from GraftSet-Video, Apache-2.0. Image generators alone missed AI video.
"""

import hashlib
import io
import json
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from config import DATA_DIR, MODEL_DIR, REPORT_DIR
from features import (
    EMBEDDING_COLUMNS, FRAME_COLUMNS, embed_images, load_images, load_train_rows,
    stored_path,
)

FULL_REPO = "OwensLab/CommunityForensics"
SMALL_REPO = "OwensLab/CommunityForensics-Small"

# (repo, file). Commercial generators (Midjourney, DALL-E, Imagen, Firefly, FLUX,
# Ideogram), open models from 3 spread out files, and real images from 8 files.
SOURCES = [
    (FULL_REPO, "data/commercial/HFCF_Commercial_0.parquet"),
    (FULL_REPO, "data/commercial/HFCF_Commercial_1.parquet"),
    *[(SMALL_REPO, f"data/HFCF_small_{i}.parquet") for i in (0, 32, 64)],
    *[(SMALL_REPO, f"data/HFCF_small_{i}.parquet") for i in (95, 106, 118, 129, 141, 152, 164, 175)],
]

# YouTube-8M video level files, about 930 videos each. Videos are listed under
# 4 character codes that the lookup service turns into real YouTube IDs
YT8M_FILE_URL = "http://us.data.yt8m.org/2/video/train/{}.tfrecord"
YT8M_LOOKUP_URL = "http://data.yt8m.org/2/j/i/{}/{}.js"
YT8M_FILES = ["trainAa", "trainBk", "trainCw", "trainDf", "trainEp",
              "trainFz", "trainGj", "trainHt", "trainJc", "trainKm"]
MIN_IMAGE_WIDTH = 200   # anything smaller is a placeholder, not a real frame

# AI video, one folder per generator. Every video is 832x480, 81 frames
VIDEO_REPO = "simuler/GraftSet-Video"
VIDEO_GENERATORS = ["hailuo", "kling3", "kling_2_5", "seedance2", "seedance_1_5",
                    "sora2", "veo3_1", "vidu_q2", "wan2_2"]
VIDEO_FRAME_NUMBERS = [16, 40, 64]   # early, middle and late, like YouTube's 3 frames

EXTERNAL_DIR = DATA_DIR / "external"
DOWNLOAD_DIR = EXTERNAL_DIR / "download"
EMBEDDING_DIR = EXTERNAL_DIR / "embeddings"
PROBE_PATH = MODEL_DIR / "visual_probe.joblib"

C_VALUES = [0.1, 1, 10]
HOLDOUT_PERCENT = 20
BATCH_ROWS = 256
JPEG_QUALITY = (60, 90)

# how often each kind of YouTube image is imitated, matching what collect.py stores:
# 480x360 frames with black bars above and below, 1280x720 thumbnails, and
# 480x360 frames with bars at the sides for vertical videos
LOOKS = ["landscape_frame", "thumbnail", "vertical_frame"]
LOOK_WEIGHTS = [0.55, 0.35, 0.10]


# ---------- making images look like YouTube's ----------

def center_crop(image, aspect: float):
    width, height = image.size
    if width / height > aspect:
        new_width = round(height * aspect)
        left = (width - new_width) // 2
        return image.crop((left, 0, left + new_width, height))
    new_height = round(width / aspect)
    top = (height - new_height) // 2
    return image.crop((0, top, width, top + new_height))


def youtube_like(image, rng: np.random.Generator):
    """Crops, resizes, letterboxes and JPEG compresses an image the way YouTube's
    thumbnails and auto frames are, so the model learns AI artifacts that survive
    YouTube's processing instead of differences in image quality."""
    from PIL import Image

    image = image.convert("RGB")
    look = rng.choice(LOOKS, p=LOOK_WEIGHTS)
    if look == "thumbnail":
        out = center_crop(image, 16 / 9).resize((1280, 720), Image.BICUBIC)
    else:
        if look == "landscape_frame":
            content = center_crop(image, 16 / 9).resize((480, 270), Image.BICUBIC)
        else:
            content = center_crop(image, 9 / 16).resize((202, 360), Image.BICUBIC)
        out = Image.new("RGB", (480, 360))
        out.paste(content, ((480 - content.width) // 2, (360 - content.height) // 2))

    return reencode(out, rng)


def reencode(image, rng: np.random.Generator):
    """Saves as a JPEG of random quality. Every training image, AI or real, ends
    with this step, so compression cannot tell the two apart."""
    from PIL import Image

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=int(rng.integers(*JPEG_QUALITY, endpoint=True)))
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def _prepare(item):
    """Decodes and converts one image. Returns None for a broken one."""
    from PIL import Image

    index, data, seed = item
    try:
        with Image.open(io.BytesIO(data)) as image:
            return index, youtube_like(image, np.random.default_rng(seed))
    except Exception:
        return index, None


# ---------- build ----------

def embedding_path(filename: str) -> Path:
    return EMBEDDING_DIR / f"{Path(filename).stem}.parquet"


def build_one(repo: str, filename: str) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    out_path = embedding_path(filename)
    if out_path.exists():
        print(f"{filename}: already embedded, skipped")
        return

    print(f"{filename}: downloading")
    local = Path(hf_hub_download(repo, filename, repo_type="dataset", local_dir=DOWNLOAD_DIR))

    columns = ["image_data", "label", "model_name", "subset", "real_source"]
    seed_base = int(hashlib.sha1(filename.encode()).hexdigest(), 16) % 10**9

    parts, done = [], 0
    # the file is opened with "with" so Windows lets it be deleted afterwards.
    # buffer_size streams it in pieces, so a 10 GB file is never all in memory
    with open(local, "rb") as handle, ThreadPoolExecutor(max_workers=8) as pool:
        parquet = pq.ParquetFile(handle, buffer_size=8 * 1024 * 1024)
        for batch in parquet.iter_batches(batch_size=BATCH_ROWS, columns=columns):
            rows = batch.to_pydict()
            items = [(i, data, seed_base + done + i) for i, data in enumerate(rows["image_data"])]
            prepared = [p for p in pool.map(_prepare, items) if p[1] is not None]
            if prepared:
                keep = [i for i, _ in prepared]
                embeddings = embed_images([image for _, image in prepared])
                part = pd.DataFrame(embeddings, columns=EMBEDDING_COLUMNS)
                part.insert(0, "label", [int(rows["label"][i]) for i in keep])
                part.insert(1, "model_name", [rows["model_name"][i] or "" for i in keep])
                part.insert(2, "subset", [rows["subset"][i] or "" for i in keep])
                part.insert(3, "real_source", [str(rows["real_source"][i] or "") for i in keep])
                part.insert(4, "source_file", filename)
                parts.append(part)
            done += len(items)
            print(f"\r  {done}/{parquet.metadata.num_rows} images", end="", flush=True)
    print()

    EMBEDDING_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(parts, ignore_index=True).to_parquet(out_path, index=False)
    local.unlink()
    print(f"  saved {out_path.name}, deleted the download")


def fetch(url: str) -> bytes | None:
    """GET a URL. None when it does not exist or the request fails."""
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            return response.read()
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        return None


def yt8m_codes(tfrecord: bytes) -> list[str]:
    """The 4 character video codes in a YouTube-8M file. A TFRecord file is a
    list of records, each an 8 byte length, a 4 byte checksum, the data and
    another 4 byte checksum. The code sits under the "id" key in each record."""
    codes, pos = [], 0
    while pos + 12 <= len(tfrecord):
        (length,) = struct.unpack("<Q", tfrecord[pos:pos + 8])
        record = tfrecord[pos + 12:pos + 12 + length]
        match = re.search(rb"\n\x02id\x12\x08\n\x06\n\x04(.{4})", record, re.S)
        if match:
            codes.append(match.group(1).decode("ascii", "replace"))
        pos += 16 + length
    return codes


def youtube_id(code: str) -> str | None:
    body = fetch(YT8M_LOOKUP_URL.format(code[:2], code))
    match = re.search(rb'i\("[^"]+","([A-Za-z0-9_-]{11})"\)', body or b"")
    return match.group(1).decode() if match else None


def youtube_images(video_id: str) -> list:
    """The 3 auto frames plus the full size thumbnail when it exists, prepared
    the same way as everything else. Deleted videos give nothing."""
    from PIL import Image

    rng = np.random.default_rng(int(hashlib.sha1(video_id.encode()).hexdigest(), 16) % 10**9)
    images = []
    for name in ("hq1", "hq2", "hq3", "maxresdefault"):
        data = fetch(f"https://i.ytimg.com/vi/{video_id}/{name}.jpg")
        if not data:
            continue
        try:
            with Image.open(io.BytesIO(data)) as image:
                image = image.convert("RGB")
        except Exception:
            continue
        if image.width < MIN_IMAGE_WIDTH:
            continue
        if name == "maxresdefault" and image.size != (1280, 720):
            image = center_crop(image, 16 / 9).resize((1280, 720), Image.BICUBIC)
        images.append(reencode(image, rng))
    return images


def build_youtube_one(name: str) -> None:
    out_path = EMBEDDING_DIR / f"yt8m_{name}.parquet"
    if out_path.exists():
        print(f"yt8m {name}: already embedded, skipped")
        return
    tfrecord = fetch(YT8M_FILE_URL.format(name))
    if not tfrecord:
        print(f"yt8m {name}: file not available, skipped")
        return
    codes = yt8m_codes(tfrecord)

    with ThreadPoolExecutor(max_workers=8) as pool:
        video_ids = [v for v in pool.map(youtube_id, codes) if v]
        per_video = list(pool.map(youtube_images, video_ids))
    images = [image for video in per_video for image in video]
    owners = [vid for vid, video in zip(video_ids, per_video) for _ in video]
    print(f"yt8m {name}: {len(codes)} videos listed, {len(video_ids)} looked up, "
          f"{sum(1 for v in per_video if v)} still online, {len(images)} images")

    part = pd.DataFrame(embed_images(images), columns=EMBEDDING_COLUMNS)
    part.insert(0, "label", 0)
    part.insert(1, "model_name", "")
    part.insert(2, "subset", "YouTube")
    part.insert(3, "real_source", "YouTube-8M")
    part.insert(4, "source_file", f"yt8m/{name}")
    part.insert(5, "video_id", owners)
    EMBEDDING_DIR.mkdir(parents=True, exist_ok=True)
    part.to_parquet(out_path, index=False)


def video_frames(path: Path) -> list:
    """3 frames from one video, read with ffmpeg."""
    from PIL import Image

    pick = "+".join(f"eq(n\\,{n})" for n in VIDEO_FRAME_NUMBERS)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-i", str(path), "-vf", f"select={pick}",
             "-fps_mode", "passthrough", str(Path(tmp) / "%d.png")],
            capture_output=True,
        )
        frames = []
        for png in sorted(Path(tmp).glob("*.png")):
            with Image.open(png) as image:
                frames.append(image.convert("RGB"))
        return frames


def build_video_one(generator: str) -> None:
    from huggingface_hub import snapshot_download

    out_path = EMBEDDING_DIR / f"graft_{generator}.parquet"
    if out_path.exists():
        print(f"video {generator}: already embedded, skipped")
        return
    print(f"video {generator}: downloading")
    folder = Path(snapshot_download(VIDEO_REPO, repo_type="dataset", local_dir=DOWNLOAD_DIR,
                                    allow_patterns=[f"videos/{generator}/*"]))
    videos = sorted((folder / "videos" / generator).glob("*.mp4"))

    def prepare(video):
        rng = np.random.default_rng(int(hashlib.sha1(video.name.encode()).hexdigest(), 16) % 10**9)
        return [youtube_like(frame, rng) for frame in video_frames(video)]

    with ThreadPoolExecutor(max_workers=8) as pool:
        per_video = list(pool.map(prepare, videos))
    images = [image for frames in per_video for image in frames]
    print(f"video {generator}: {len(videos)} videos, {len(images)} frames")

    part = pd.DataFrame(embed_images(images), columns=EMBEDDING_COLUMNS)
    part.insert(0, "label", 1)
    part.insert(1, "model_name", generator)
    part.insert(2, "subset", "Video")
    part.insert(3, "real_source", "")
    part.insert(4, "source_file", f"graftset/{generator}")
    part.insert(5, "video_id", [v.stem for v, frames in zip(videos, per_video) for _ in frames])
    EMBEDDING_DIR.mkdir(parents=True, exist_ok=True)
    part.to_parquet(out_path, index=False)
    shutil.rmtree(DOWNLOAD_DIR, ignore_errors=True)


def build() -> None:
    for repo, filename in SOURCES:
        build_one(repo, filename)
    shutil.rmtree(DOWNLOAD_DIR, ignore_errors=True)
    for name in YT8M_FILES:
        build_youtube_one(name)
    for generator in VIDEO_GENERATORS:
        build_video_one(generator)


# ---------- train ----------

def load_external() -> pd.DataFrame:
    missing = [f for _, f in SOURCES if not embedding_path(f).exists()]
    if missing:
        sys.exit(f"Run build first, {len(missing)} files are not embedded yet")
    files = [embedding_path(f) for _, f in SOURCES]
    files += [p for name in YT8M_FILES if (p := EMBEDDING_DIR / f"yt8m_{name}.parquet").exists()]
    files += [p for g in VIDEO_GENERATORS if (p := EMBEDDING_DIR / f"graft_{g}.parquet").exists()]
    return pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)


def in_holdout(key: str) -> bool:
    return int(hashlib.sha1(key.encode("utf-8")).hexdigest(), 16) % 100 < HOLDOUT_PERCENT


def new_probe(c: float):
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(class_weight="balanced", max_iter=3000, C=c)


def score_images(probe, embeddings: np.ndarray) -> np.ndarray:
    return probe.predict_proba(pd.DataFrame(embeddings, columns=EMBEDDING_COLUMNS))[:, 1]


def youtube_scores(probe) -> pd.DataFrame:
    """Probe scores for each train split video. Each image is scored on its own,
    then combined a few different ways to compare."""
    rows = []
    for row in load_train_rows():
        thumb = embed_images(load_images([stored_path(row["thumb_path"])]))
        frames = embed_images(load_images([stored_path(row[c]) for c in FRAME_COLUMNS]))
        thumb_score = score_images(probe, thumb) if len(thumb) else np.array([])
        frame_scores = score_images(probe, frames) if len(frames) else np.array([])
        all_scores = np.concatenate([thumb_score, frame_scores])
        rows.append({
            "video_id": row["video_id"],
            "channel_title": row["channel_title"],
            "ai_visuals": row["ai_visuals"],
            "ai_thumbnail": row["ai_thumbnail"],
            "label": row["label"],
            "frames_mean": frame_scores.mean() if len(frame_scores) else np.nan,
            "frames_max": frame_scores.max() if len(frame_scores) else np.nan,
            "all_mean": all_scores.mean() if len(all_scores) else np.nan,
            "thumbnail": thumb_score[0] if len(thumb_score) else np.nan,
        })
    return pd.DataFrame(rows)


def train() -> None:
    from sklearn.metrics import average_precision_score, roc_auc_score

    data = load_external()
    X, y = data[EMBEDDING_COLUMNS], data["label"].to_numpy()
    youtube_real = (data["subset"] == "YouTube").to_numpy()
    print(f"{len(data)} images, {int(y.sum())} AI from {data.loc[y == 1, 'model_name'].nunique()} "
          f"generators, {int((y == 0).sum())} real ({int(youtube_real.sum())} from YouTube)")

    # hold out whole generators, so the score says how well it catches generators
    # it never saw, which is the situation with every new AI tool
    holdout = np.array([
        in_holdout(f"gen:{m}") if label == 1 else in_holdout(f"real:{i}")
        for i, (m, label) in enumerate(zip(data["model_name"], y))
    ])
    by_c = {}
    for c in C_VALUES:
        probe = new_probe(c).fit(X[~holdout], y[~holdout])
        scores = score_images(probe, X[holdout].to_numpy())
        by_c[c] = float(roc_auc_score(y[holdout], scores))
        # the harder half: held out AI against held out real YouTube images
        hard = youtube_real[holdout] | (y[holdout] == 1)
        vs_youtube = (float(roc_auc_score(y[holdout][hard], scores[hard]))
                      if youtube_real[holdout].any() else float("nan"))
        print(f"  C={c}: AUC on held out generators {by_c[c]:.3f}, "
              f"against real YouTube images only {vs_youtube:.3f}")
    best_c = max(by_c, key=by_c.get)

    # the question that matters most: does it catch a commercial image or video
    # generator it never saw?
    real_holdout = holdout & (y == 0)
    unseen_commercial = {}
    named = data["subset"].isin(["Commercial", "Video"])
    for generator in sorted(data.loc[named, "model_name"].unique()):
        target = (data["model_name"] == generator).to_numpy()
        probe = new_probe(best_c).fit(X[~target & ~real_holdout], y[~target & ~real_holdout])
        scored = target | real_holdout
        unseen_commercial[generator] = float(
            roc_auc_score(y[scored], score_images(probe, X[scored].to_numpy()))
        )
        print(f"  never saw {generator:<16} AUC {unseen_commercial[generator]:.3f}")

    probe = new_probe(best_c).fit(X, y)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(probe, PROBE_PATH)

    # the real test: our own YouTube train videos, which the probe never saw
    youtube = youtube_scores(probe)
    current = json.loads((REPORT_DIR / "cv_metrics.json").read_text())
    current_auc = current["metrics"]["visuals vs ai_visuals"]["roc_auc"]

    def auc_ap(target: str, score: str) -> dict:
        usable = youtube.dropna(subset=[score])
        return {
            "roc_auc": float(roc_auc_score(usable[target], usable[score])),
            "average_precision": float(average_precision_score(usable[target], usable[score])),
        }

    variants = ["frames_mean", "frames_max", "all_mean", "thumbnail"]
    on_youtube = {v: {"vs_ai_visuals": auc_ap("ai_visuals", v), "vs_label": auc_ap("label", v)}
                  for v in variants}
    thumbnail_only = (youtube["ai_thumbnail"] == 1) & (youtube["ai_visuals"] == 0)
    group_means = {
        v: {
            "ai_visuals": float(youtube.loc[youtube["ai_visuals"] == 1, v].mean()),
            "ai_thumbnail_but_real_visuals": float(youtube.loc[thumbnail_only, v].mean()),
            "fully_real": float(youtube.loc[youtube["label"] == 0, v].mean()),
        }
        for v in variants
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "visual_probe_eval.json").write_text(json.dumps({
        "created_at": datetime.now(timezone.utc).isoformat(),
        "external_images": len(data),
        "external_ai": int(y.sum()),
        "external_generators": int(data.loc[y == 1, "model_name"].nunique()),
        "external_youtube_real": int(youtube_real.sum()),
        "c_by_holdout_auc": {str(k): v for k, v in by_c.items()},
        "best_c": best_c,
        "unseen_commercial_generator_auc": unseen_commercial,
        "youtube_train_videos": len(youtube),
        "current_visuals_cv_auc": current_auc,
        "on_youtube": on_youtube,
        "mean_score_by_group": group_means,
        "per_video": youtube.round(4).to_dict(orient="records"),
    }, indent=2))

    print(f"\nOn our {len(youtube)} train videos (current visuals model CV AUC {current_auc:.3f})")
    print(f"{'variant':<14}{'AUC ai_visuals':>16}{'AP':>8}{'AUC label':>12}"
          f"{'mean AI visuals':>17}{'mean AI thumb only':>20}{'mean real':>11}")
    for v in variants:
        r, g = on_youtube[v], group_means[v]
        print(f"{v:<14}{r['vs_ai_visuals']['roc_auc']:>16.3f}{r['vs_ai_visuals']['average_precision']:>8.3f}"
              f"{r['vs_label']['roc_auc']:>12.3f}{g['ai_visuals']:>17.3f}"
              f"{g['ai_thumbnail_but_real_visuals']:>20.3f}{g['fully_real']:>11.3f}")
    print(f"\nSaved {PROBE_PATH} and reports/visual_probe_eval.json")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("build", "train"):
        sys.exit("Usage: python src/visual_probe.py build|train")
    if sys.argv[1] == "build":
        build()
    else:
        train()
