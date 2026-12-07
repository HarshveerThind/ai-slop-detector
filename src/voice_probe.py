"""Trains a voice model on public AI and real speech instead of trusting a
pretrained detector as it is, the same way visual_probe.py does for visuals.

Run from the repo root:
    python src/voice_probe.py build   # download YouTube audio, embed everything
    python src/voice_probe.py train   # train, then test on our train split videos

Each 5 second window becomes the voice model's hidden states at a few layers
(features.window_embeddings), and a logistic regression learns AI vs real from
them. build saves one embedding file per source, so it can be stopped and rerun.

Data:
- MLAAD-tiny (Müller et al.), CC BY-NC 4.0, non-commercial use only. AI speech
  from 64 TTS systems, including Cartesia Sonic-3, Resemble.ai, Chatterbox, Fish,
  Higgs Audio and Edge-TTS, plus real read speech from M-AILABS.
- Real YouTube audio from videos in YouTube-8M (Google, 2016-2018), from before
  modern TTS. Without it the model learns "not a clean audiobook" instead of "AI",
  and flags music, gaming and vlogs.
Half of the MLAAD clips, AI and real alike, get YouTube audio mixed in under the
speech, so background music cannot become a sign of either side.
"""

import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from config import DATA_DIR, MODEL_DIR, RANDOM_SEED, REPORT_DIR, SAMPLE_RATE, VOICE_MODEL
from features import (
    VOICE_LAYERS, VOICE_WINDOW_SECONDS, load_train_rows, load_voice_audio,
    stored_path, voice_cache_path, voice_probe_score, voice_windows, window_embeddings,
)

MLAAD_DIR = DATA_DIR / "external" / "mlaad_tiny"
YT_AUDIO_DIR = DATA_DIR / "external" / "yt8m_audio"
EMBED_DIR = DATA_DIR / "external" / "voice_embeddings"
PROBE_FILE = "voice_probe.joblib"

YT_CLIPS = 1500              # real YouTube clips to download
MIX_SHARE = 0.5              # share of MLAAD clips that get YouTube audio under them
SNR_DB = (5, 20)             # speech this many dB louder than the background
C_VALUES = [0.001, 0.01, 0.1, 1.0]
N_FOLDS = 5


# ---------- audio helpers ----------

def read_16k(path: Path) -> np.ndarray | None:
    """Any WAV as 16 kHz mono float32. None when unreadable or silent."""
    import soundfile as sf
    from scipy.signal import resample_poly

    try:
        audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception:
        return None
    audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        divisor = np.gcd(rate, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // divisor, rate // divisor).astype(np.float32)
    if audio.size == 0 or np.abs(audio).max() < 1e-4:
        return None
    return audio


def mix(speech: np.ndarray, background: np.ndarray, snr_db: float, offset: int) -> np.ndarray:
    """Speech with background underneath at the given signal to noise ratio.
    The background is looped when it is shorter than the speech."""
    reps = int(np.ceil((offset + len(speech)) / len(background)))
    bed = np.tile(background, max(reps, 1))[offset:offset + len(speech)]
    speech_power = np.mean(speech ** 2)
    bed_power = np.mean(bed ** 2)
    if bed_power == 0 or speech_power == 0:
        return speech
    bed = bed * np.sqrt(speech_power / (bed_power * 10 ** (snr_db / 10)))
    out = speech + bed
    peak = np.abs(out).max()
    return (out / peak * 0.99).astype(np.float32) if peak > 1 else out.astype(np.float32)


def first_window(audio: np.ndarray) -> np.ndarray:
    return audio[:VOICE_WINDOW_SECONDS * SAMPLE_RATE]


# ---------- build ----------

def youtube_ids() -> list[str]:
    """Pre-2018 YouTube videos, from the YouTube-8M files the visuals probe used."""
    files = sorted((DATA_DIR / "external" / "embeddings").glob("yt8m_*.parquet"))
    ids = sorted({v for f in files for v in pd.read_parquet(f, columns=["video_id"])["video_id"]})
    random.Random(RANDOM_SEED).shuffle(ids)
    return ids


def download_youtube_audio() -> list[Path]:
    from collect import fetch_audio

    YT_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    failed_path = YT_AUDIO_DIR / "failed.json"
    failed = set(json.loads(failed_path.read_text())) if failed_path.exists() else set()
    have = {p.stem for p in YT_AUDIO_DIR.glob("*.wav")}
    todo = [v for v in youtube_ids() if v not in have | failed][:max(YT_CLIPS - len(have), 0)]
    print(f"YouTube audio: {len(have)} clips already, downloading {len(todo)}")

    def one(video_id):
        try:
            fetch_audio(video_id, 0, out_dir=YT_AUDIO_DIR)
            return None
        except Exception:
            return video_id

    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, bad in enumerate(pool.map(one, todo), 1):
            if bad:
                failed.add(bad)
            if i % 100 == 0:
                print(f"  {i}/{len(todo)}", flush=True)
                failed_path.write_text(json.dumps(sorted(failed)))
    failed_path.write_text(json.dumps(sorted(failed)))
    return sorted(YT_AUDIO_DIR.glob("*.wav"))[:YT_CLIPS]


def save_part(name: str, embeddings: list, meta: list[dict]) -> None:
    EMBED_DIR.mkdir(parents=True, exist_ok=True)
    part = pd.DataFrame(np.stack(embeddings), columns=[f"e{i}" for i in range(len(embeddings[0]))])
    part = pd.concat([pd.DataFrame(meta), part], axis=1)
    part.to_parquet(EMBED_DIR / f"{name}.parquet", index=False)
    print(f"  saved {name}: {len(part)} windows", flush=True)


def build_youtube(clips: list[Path]) -> None:
    if (EMBED_DIR / "youtube.parquet").exists():
        print("youtube: already embedded, skipped")
        return
    embeddings, meta = [], []
    for i, path in enumerate(clips, 1):
        audio = load_voice_audio(path)
        if audio is None:
            continue
        for window in window_embeddings(voice_windows(audio), VOICE_MODEL["model_id"]):
            embeddings.append(window)
            meta.append({"label": 0, "system": "youtube", "group": path.stem, "mixed": 0})
        if i % 200 == 0:
            print(f"  youtube {i}/{len(clips)}", flush=True)
    save_part("youtube", embeddings, meta)


def mlaad_folders() -> list[tuple[str, int, Path]]:
    """(name, label, folder) for every TTS system and every real speech folder."""
    folders = []
    for lang_dir in sorted((MLAAD_DIR / "fake").iterdir()):
        for system_dir in sorted(p for p in lang_dir.iterdir() if p.is_dir()):
            folders.append((f"{lang_dir.name}/{system_dir.name}", 1, system_dir))
    real_dirs = sorted({p.parent for p in (MLAAD_DIR / "original").rglob("*.wav")})
    folders += [(f"real/{d.relative_to(MLAAD_DIR / 'original').as_posix()}", 0, d) for d in real_dirs]
    return folders


def book_of(path: Path) -> str:
    """M-AILABS files are named <book>_<chapter>_f<number>.wav."""
    return re.sub(r"(_\d+)?_f\d+$", "", path.stem)


def safe_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name)


def build_mlaad(backgrounds: list[np.ndarray]) -> None:
    rng = np.random.default_rng(RANDOM_SEED)
    for name, label, folder in mlaad_folders():
        out_name = f"mlaad_{safe_name(name)}"
        if (EMBED_DIR / f"{out_name}.parquet").exists():
            continue
        windows, meta = [], []
        for path in sorted(folder.glob("*.wav")):
            audio = read_16k(path)
            if audio is None:
                continue
            window = first_window(audio)
            mixed = rng.random() < MIX_SHARE
            if mixed:
                background = backgrounds[rng.integers(len(backgrounds))]
                window = mix(window, background, rng.uniform(*SNR_DB),
                             int(rng.integers(len(background))))
            windows.append(window)
            # for holdouts, AI speech is grouped by system across languages,
            # real speech by audiobook
            meta.append({"label": label, "system": name if label else "m-ailabs",
                         "group": name.split("/", 1)[1] if label else f"{name}/{book_of(path)}",
                         "mixed": int(mixed)})
        if windows:
            save_part(out_name, list(window_embeddings(windows, VOICE_MODEL["model_id"])), meta)


def build() -> None:
    clips = download_youtube_audio()
    build_youtube(clips)
    backgrounds = [a for a in (load_voice_audio(p) for p in clips) if a is not None]
    build_mlaad(backgrounds)


# ---------- train ----------

def load_embeddings() -> pd.DataFrame:
    return pd.concat([pd.read_parquet(p) for p in sorted(EMBED_DIR.glob("*.parquet"))],
                     ignore_index=True)


def new_probe(c: float):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=c, max_iter=3000, class_weight="balanced"))


def holdout_folds(data: pd.DataFrame) -> list:
    """Folds where whole groups are held out: an AI system, a real speech folder
    or a YouTube video is never in both the fitting and the scoring side."""
    from sklearn.model_selection import GroupKFold

    return list(GroupKFold(n_splits=N_FOLDS).split(data, data["label"], data["group"]))


def heldout_auc(data: pd.DataFrame, X: np.ndarray, c: float, folds: list) -> tuple[float, np.ndarray]:
    from sklearn.metrics import roc_auc_score

    scores = np.zeros(len(data))
    for fit_idx, score_idx in folds:
        probe = new_probe(c).fit(X[fit_idx], data["label"].to_numpy()[fit_idx])
        scores[score_idx] = probe.predict_proba(X[score_idx])[:, 1]
    return float(roc_auc_score(data["label"], scores)), scores


def our_videos(probe) -> dict:
    """The probe and the current detector on our train split videos, which the
    probe never saw. Uses the detector's voice cache built by features.py."""
    from sklearn.metrics import roc_auc_score

    rows = load_train_rows()
    probe_scores = {r["video_id"]: voice_probe_score(stored_path(r["audio_path"]), probe,
                                                     VOICE_MODEL["model_id"]) for r in rows}
    cache_path = voice_cache_path(VOICE_MODEL["model_id"])
    detector = (pd.read_parquet(cache_path).set_index("video_id")["voice"].to_dict()
                if cache_path.exists() else {})
    out = {}
    for name, keep in {
        "hand labeled, ai_voice": lambda r: r["source"] == "hand" and r["ai_voice"] is not None,
        "all, ai_voice": lambda r: r["ai_voice"] is not None,
    }.items():
        picked = [r for r in rows if keep(r) and not np.isnan(probe_scores[r["video_id"]])]
        y = [r["ai_voice"] for r in picked]
        entry = {"rows": len(picked), "positives": int(sum(y))}
        if len(set(y)) == 2:
            entry["probe_auc"] = float(roc_auc_score(y, [probe_scores[r["video_id"]] for r in picked]))
            have = [r for r in picked if not np.isnan(detector.get(r["video_id"], np.nan))]
            if len({r["ai_voice"] for r in have}) == 2:
                entry["detector_auc"] = float(roc_auc_score(
                    [r["ai_voice"] for r in have], [detector[r["video_id"]] for r in have]))
        out[name] = entry
    by_source = {}
    for r in rows:
        score = probe_scores[r["video_id"]]
        if not np.isnan(score):
            by_source.setdefault(r["source"], []).append(score)
    out["mean probe score by source"] = {k: float(np.mean(v)) for k, v in by_source.items()}
    return out


def train() -> None:
    data = load_embeddings()
    X = data[[c for c in data.columns if c.startswith("e")]].to_numpy(dtype=np.float32)
    layer_size = X.shape[1] // len(VOICE_LAYERS)
    print(f"{len(data)} windows: {int(data['label'].sum())} AI from "
          f"{data.loc[data['label'] == 1, 'system'].nunique()} systems, "
          f"{int((data['label'] == 0).sum())} real "
          f"({int((data['system'] == 'youtube').sum())} from YouTube)")

    folds = holdout_folds(data)
    results = {}
    for c in C_VALUES:
        auc, _ = heldout_auc(data, X, c, folds)
        results[c] = auc
        print(f"  C={c:<6} held out AUC {auc:.4f}", flush=True)
    best_c = max(results, key=results.get)
    _, scores = heldout_auc(data, X, best_c, folds)

    from sklearn.metrics import roc_auc_score
    real_youtube = data["system"] == "youtube"
    per_system = {}
    for system in sorted(data.loc[data["label"] == 1, "system"].unique()):
        keep = (data["system"] == system) | real_youtube
        per_system[system] = float(roc_auc_score(data["label"][keep], scores[keep]))
    youtube_false_alarm = float(np.mean(scores[real_youtube] >= 0.5))

    probe = new_probe(best_c).fit(X, data["label"])
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(probe, MODEL_DIR / PROBE_FILE)

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "voice_model": VOICE_MODEL["model_id"],
        "layers": list(VOICE_LAYERS),
        "layer_size": layer_size,
        "windows": len(data),
        "c_search_heldout_auc": {str(k): v for k, v in results.items()},
        "best_c": best_c,
        "heldout_auc_vs_real_youtube_by_system": per_system,
        "youtube_windows_over_0_5": youtube_false_alarm,
        "our_train_split": our_videos(probe),
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "voice_probe_eval.json").write_text(json.dumps(report, indent=2))
    worst = sorted(per_system.items(), key=lambda p: p[1])[:5]
    print(f"\nBest C {best_c}. Held out AUC against real YouTube, worst systems:")
    for system, auc in worst:
        print(f"  {system:<40}{auc:.3f}")
    print(f"Real YouTube windows scored over 0.5: {youtube_false_alarm:.1%}")
    print(json.dumps(report["our_train_split"], indent=2))
    print(f"Saved {MODEL_DIR / PROBE_FILE}")


if __name__ == "__main__":
    commands = {"build": build, "train": train}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        print("Usage: python src/voice_probe.py " + "|".join(commands))
        sys.exit(1)
    commands[sys.argv[1]]()
