"""Collects thousands of labeled videos at once from two public sources, through
the same collector code as add_video.

Run from the repo root, in order:
    python src/bulk_collect.py discover   # find candidate videos, metadata only
    python src/bulk_collect.py report     # compare the AI and real candidates
    python src/bulk_collect.py select     # pick a matched set of channels and videos
    python src/bulk_collect.py collect    # download images and audio, insert rows

Every step saves its output in data/bulk and can be stopped and rerun.

Sources:
- AI: the YouTube AI Slop Shorts dataset (AIButtonFoundation on Hugging Face),
  Shorts from channels its users tagged as AI slop. Labeled label = 1 and
  ai_visuals = 1. A spot check of 19 channels found 17 clearly AI footage, so
  expect some label noise. ai_voice is left unknown.
- Real: channels that uploaded the videos in YouTube-8M (Google, 2016-2018),
  from before AI video tools existed, and that still post Shorts now. Their
  recent Shorts are labeled 0. Channels that disclose synthetic media or mostly
  talk about AI tools are left out, because some old channels moved to AI.
  These are different YouTube-8M files from the ones the visuals probe trained on.

The two sides are matched on format (Shorts only), upload dates and channel
size, so that the model cannot tell them apart by how they were collected.
"""

import json
import random
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np

from collect import (
    API_RETRIES, MAX_PER_CHANNEL, collect_media, fetch_metadata_batch, get_client, insert_row,
)
from config import DATA_DIR, RANDOM_SEED
from features import AI_TERMS_PATTERN, parse_time
from init_db import DB_PATH, init_db
from visual_probe import YT8M_FILE_URL, YT8M_FILES, fetch, youtube_id, yt8m_codes

BULK_DIR = DATA_DIR / "bulk"
SLOP_URL = ("https://huggingface.co/datasets/AIButtonFoundation/"
            "youtube-ai-slop-shorts-dataset/resolve/main/youtube_ai_slop_dataset.json")
SLOP_PATH = DATA_DIR / "external" / "slop_shorts.json"

# YouTube-8M files for finding real channels. None of them is in YT8M_FILES,
# which the visuals probe trained on.
REAL_YT8M_FILES = ["trainMb", "trainNs", "trainPd", "trainQx", "trainRg", "trainSv",
                   "trainTe", "trainUw", "trainVh", "trainWo", "trainXc", "trainYn",
                   "trainZf", "train0k", "train1p", "train2r", "train3t", "train4w"]
assert not set(REAL_YT8M_FILES) & set(YT8M_FILES)

MAX_SHORT_SECONDS = 180          # YouTube Shorts can be up to 3 minutes
RECENT_UPLOADS = 50              # newest uploads looked at per real channel, 1 quota unit each
REAL_CHANNEL_RATIO = 2           # stop looking once there are this many real channels per AI one
# each new YouTube-8M file costs about 1,000 of the 10,000 daily API units, and the
# deployed backend shares the same key, so a run only looks at a few
FILES_PER_RUN = 3
VIDEOS_PER_CHANNEL = 3
# the metadata model does not see channel size (features.MODEL_METADATA_FEATURES),
# and AI slop channels are mostly tiny while channels from YouTube-8M are not, so
# matching on size would only throw most of the AI channels away
MATCH_ON_SIZE = False
# both sides only use Shorts uploaded in this window. AI slop took off in 2024,
# and the AI dataset was collected in February 2026, so later real videos would
# make "new video" look like "real video"
WINDOW_START = "2024-01-01T00:00:00Z"
WINDOW_END = "2026-02-15T00:00:00Z"
AI_TALK_SHARE = 0.5              # real channels where this share of videos mention AI are dropped
AI_WORD = re.compile(r"\bai\b", re.I)


# ---------- small helpers ----------

def save(name: str, data) -> None:
    BULK_DIR.mkdir(parents=True, exist_ok=True)
    (BULK_DIR / name).write_text(json.dumps(data), encoding="utf-8")


def load(name: str):
    path = BULK_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def is_short(row: dict) -> bool:
    return 0 < (row["duration_seconds"] or 0) <= MAX_SHORT_SECONDS


def in_window(row: dict) -> bool:
    return WINDOW_START <= (row["published_at"] or "") < WINDOW_END


def mentions_ai(row: dict) -> bool:
    text = f"{row['title'] or ''}\n{row['description'] or ''}"
    return bool(AI_TERMS_PATTERN.search(text.lower()) or AI_WORD.search(text))


def uploads_playlist(channel_id: str) -> str:
    """Every channel's uploads playlist ID is its channel ID with UC changed to UU."""
    return "UU" + channel_id[2:]


def subs_bin(subs) -> str:
    """Channel size bucket used for matching the two sides."""
    if subs is None:
        return "hidden"
    edges = [(1_000, "<1k"), (10_000, "1k-10k"), (100_000, "10k-100k"), (1_000_000, "100k-1M")]
    return next((name for edge, name in edges if subs < edge), "1M+")


SUB_BINS = ["<1k", "1k-10k", "10k-100k", "100k-1M", "1M+", "hidden"]


# ---------- discover ----------

def slop_video_ids() -> list[str]:
    if not SLOP_PATH.exists():
        body = fetch(SLOP_URL)
        if not body:
            raise RuntimeError("Could not download the AI Slop Shorts dataset")
        SLOP_PATH.parent.mkdir(parents=True, exist_ok=True)
        SLOP_PATH.write_bytes(body)
    data = json.loads(SLOP_PATH.read_text(encoding="utf-8"))
    return sorted({short["videoId"] for channel in data
                   if channel.get("labels", {}).get("slopChannel")
                   for short in channel["shorts"]})


def discover_ai(yt) -> None:
    if load("ai_candidates.json") is not None:
        print("AI candidates already found, skipped")
        return
    ids = slop_video_ids()
    rows = fetch_metadata_batch(ids, yt)
    shorts = [row for row in rows.values() if is_short(row)]
    print(f"AI: {len(ids)} listed, {len(rows)} still online, {len(shorts)} Shorts, "
          f"{len({r['channel_id'] for r in shorts})} channels")
    save("ai_candidates.json", shorts)


def recent_upload_ids(yt, channel_id: str) -> list[str]:
    try:
        items = yt.playlistItems().list(
            part="contentDetails", playlistId=uploads_playlist(channel_id),
            maxResults=RECENT_UPLOADS,
        ).execute(num_retries=API_RETRIES).get("items", [])
    except Exception:          # channels with no uploads playlist answer 404
        return []
    return [item["contentDetails"]["videoId"] for item in items]


def discover_real_file(yt, name: str) -> list[dict]:
    cached = load(f"real_{name}.json")
    if cached is not None:
        return cached
    tfrecord = fetch(YT8M_FILE_URL.format(name))
    if not tfrecord:
        print(f"  {name}: file not available, skipped")
        save(f"real_{name}.json", [])
        return []
    with ThreadPoolExecutor(max_workers=16) as pool:
        old_ids = [v for v in pool.map(youtube_id, yt8m_codes(tfrecord)) if v]
    channel_ids = sorted({row["channel_id"] for row in fetch_metadata_batch(old_ids, yt).values()})

    recent_ids = []
    for channel_id in channel_ids:
        recent_ids += recent_upload_ids(yt, channel_id)
    recent = list(fetch_metadata_batch(recent_ids, yt).values())

    by_channel = defaultdict(list)
    for row in recent:
        by_channel[row["channel_id"]].append(row)
    kept = []
    for rows in by_channel.values():
        if any(r["disclosure_flag"] for r in rows):
            continue
        if sum(mentions_ai(r) for r in rows) >= AI_TALK_SHARE * len(rows):
            continue
        kept += [r for r in rows if is_short(r) and in_window(r)]

    print(f"  {name}: {len(old_ids)} old videos, {len(channel_ids)} channels online, "
          f"{len({r['channel_id'] for r in kept})} with Shorts in the window, {len(kept)} Shorts",
          flush=True)
    save(f"real_{name}.json", kept)
    return kept


def quota_exceeded(error: Exception) -> bool:
    return "quotaExceeded" in str(error) or "dailyLimitExceeded" in str(error)


def discover() -> None:
    yt = get_client()
    try:
        discover_ai(yt)
        ai_channels = len({r["channel_id"] for r in ai_candidates()})
        print(f"Real: Shorts published from {WINDOW_START[:10]} to {WINDOW_END[:10]}, "
              "like the AI ones", flush=True)
        new_files = 0
        for name in REAL_YT8M_FILES:
            real_channels = len({r["channel_id"] for r in real_candidates()})
            if real_channels >= REAL_CHANNEL_RATIO * ai_channels:
                print(f"{real_channels} real channels found, enough")
                break
            if load(f"real_{name}.json") is not None:
                continue
            if new_files >= FILES_PER_RUN:
                print(f"Looked at {FILES_PER_RUN} new files, the rest of today's quota "
                      "is left for the live API. Run discover again tomorrow.")
                break
            discover_real_file(yt, name)
            new_files += 1
    except Exception as error:
        if not quota_exceeded(error):
            raise
        print("The YouTube API quota for today is used up. Run discover again "
              "tomorrow, it carries on where it stopped.")


def real_candidates() -> list[dict]:
    rows = []
    for name in REAL_YT8M_FILES:
        rows += load(f"real_{name}.json") or []
    return [r for r in rows if in_window(r)]


def ai_candidates() -> list[dict]:
    return [r for r in load("ai_candidates.json") or [] if in_window(r)]


# ---------- report ----------

def channels_of(rows: list[dict]) -> dict:
    """One entry per channel with its size bucket and its candidate videos."""
    out = {}
    for row in rows:
        ch = out.setdefault(row["channel_id"], {"bin": subs_bin(row["channel_subs"]), "rows": []})
        ch["rows"].append(row)
    return out


def describe(name: str, rows: list[dict]) -> None:
    channels = channels_of(rows)
    now = datetime.now(timezone.utc)
    bins = Counter(ch["bin"] for ch in channels.values())
    first = {cid: ch["rows"][0] for cid, ch in channels.items()}

    def q(values):
        values = [v for v in values if v is not None]
        return " / ".join(f"{np.percentile(values, p):,.0f}" for p in (10, 50, 90)) if values else "n/a"

    print(f"\n{name}: {len(rows)} Shorts from {len(channels)} channels")
    print("  channels by size  " + "  ".join(f"{b} {bins.get(b, 0)}" for b in SUB_BINS))
    print(f"  subs              p10/p50/p90 {q([r['channel_subs'] for r in first.values()])}")
    print(f"  channel age, days p10/p50/p90 "
          f"{q([(now - parse_time(r['channel_created_at'])).days for r in first.values() if r['channel_created_at']])}")
    print(f"  channel videos    p10/p50/p90 {q([r['channel_video_count'] for r in first.values()])}")
    print(f"  video age, days   p10/p50/p90 {q([(now - parse_time(r['published_at'])).days for r in rows])}")
    print(f"  duration, s       p10/p50/p90 {q([r['duration_seconds'] for r in rows])}")
    print(f"  views             p10/p50/p90 {q([r['view_count'] for r in rows])}")
    print(f"  mention AI        {sum(map(mentions_ai, rows)) / max(len(rows), 1):.0%}")
    print(f"  disclosure flag   {sum(r['disclosure_flag'] for r in rows) / max(len(rows), 1):.0%}")


def report() -> None:
    describe("AI candidates", ai_candidates())
    describe("Real candidates", real_candidates())
    selected = load("selected.json")
    if selected:
        describe("Selected AI", [s["row"] for s in selected if s["label"] == 1])
        describe("Selected real", [s["row"] for s in selected if s["label"] == 0])


# ---------- select ----------

LABELS = {
    # thumbnails are not checked by anyone, so ai_thumbnail stays unknown
    "slop_shorts": {"label": 1, "ai_visuals": 1, "ai_voice": None, "ai_thumbnail": None},
    "yt8m_real": {"label": 0, "ai_visuals": 0, "ai_voice": 0, "ai_thumbnail": None},
}


def channels_in_db() -> set:
    init_db(quiet=True)
    with sqlite3.connect(DB_PATH) as conn:
        return {r[0] for r in conn.execute("SELECT DISTINCT channel_id FROM videos")}


def match_channels(ai: dict, real: dict, rng: random.Random,
                   by_size: bool = MATCH_ON_SIZE) -> tuple[list, list]:
    """The same number of AI and real channels, in every size bucket when by_size."""
    ai_pick, real_pick = [], []
    if not by_size:
        ai = {k: {**v, "bin": "all"} for k, v in ai.items()}
        real = {k: {**v, "bin": "all"} for k, v in real.items()}
    for b in SUB_BINS + ["all"]:
        a = sorted(cid for cid, ch in ai.items() if ch["bin"] == b)
        r = sorted(cid for cid, ch in real.items() if ch["bin"] == b)
        n = min(len(a), len(r))
        ai_pick += rng.sample(a, n)
        real_pick += rng.sample(r, n)
    return ai_pick, real_pick


def select() -> None:
    rng = random.Random(RANDOM_SEED)
    taken = channels_in_db()
    ai = {k: v for k, v in channels_of(ai_candidates()).items() if k not in taken}
    real = {k: v for k, v in channels_of(real_candidates()).items() if k not in taken}
    ai_pick, real_pick = match_channels(ai, real, rng)

    selected = []
    for source, channels, picks in (("slop_shorts", ai, ai_pick), ("yt8m_real", real, real_pick)):
        for cid in picks:
            rows = sorted(channels[cid]["rows"], key=lambda r: r["video_id"])
            for row in rng.sample(rows, min(VIDEOS_PER_CHANNEL, len(rows))):
                selected.append({"row": row, "source": source, "label": LABELS[source]["label"]})
    # alternate the two sides so a run that stops early is still balanced
    ai_rows = [s for s in selected if s["label"] == 1]
    real_rows = [s for s in selected if s["label"] == 0]
    rng.shuffle(ai_rows)
    rng.shuffle(real_rows)
    ordered = [s for pair in zip(ai_rows, real_rows) for s in pair]
    longer = ai_rows if len(ai_rows) > len(real_rows) else real_rows
    ordered += longer[min(len(ai_rows), len(real_rows)):]

    save("selected.json", ordered)
    print(f"Selected {len(ai_pick)} AI and {len(real_pick)} real channels, "
          f"{len(ai_rows)} AI and {len(real_rows)} real Shorts")


# ---------- collect ----------

STOP_AFTER_FAILURES = 25     # in a row, usually means YouTube is blocking downloads
WORKERS = 2
PAUSE_SECONDS = (2.0, 5.0)   # wait before each download, so YouTube does not block us
MAX_TRIES = 2                # a video that fails in this many runs is skipped for good
BLOCKED = "confirm you"      # yt-dlp's "Sign in to confirm you're not a bot": YouTube, not the video


def paced_collect(row: dict) -> dict:
    time.sleep(random.uniform(*PAUSE_SECONDS))
    return collect_media(row)


def load_failures() -> dict:
    """Video ID to the number of runs it failed in. While YouTube is blocking,
    live videos fail too, so one failure is not enough to give up on a video."""
    failures = load("failures.json") or {}
    return {k: int(v) for k, v in failures.items()}


def collect() -> None:
    selected = load("selected.json")
    if not selected:
        print("Run select first")
        return
    failures = load_failures()
    init_db(quiet=True)
    conn = sqlite3.connect(DB_PATH)
    have = {r[0] for r in conn.execute("SELECT video_id FROM videos")}
    todo = [s for s in selected if s["row"]["video_id"] not in have
            and failures.get(s["row"]["video_id"], 0) < MAX_TRIES]
    print(f"{len(selected)} selected, {len(selected) - len(todo)} done or given up on, "
          f"{len(todo)} to collect")

    added, failed, in_a_row, started = 0, 0, 0, time.time()
    try:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for i in range(0, len(todo), 50):
                batch = todo[i:i + 50]
                # metadata from discover, so this step needs no API quota. The
                # model features do not depend on when it was fetched
                jobs = [(s, pool.submit(paced_collect, s["row"])) for s in batch]
                for s, job in jobs:
                    video_id = s["row"]["video_id"]
                    try:
                        row = job.result()
                    except Exception as error:
                        if BLOCKED not in str(error):
                            failures[video_id] = failures.get(video_id, 0) + 1
                        failed += 1
                        in_a_row += 1
                        print(f"  {video_id} failed: {str(error)[:120]}")
                        continue
                    in_a_row = 0
                    insert_row(conn, row, LABELS[s["source"]], s["source"])
                    added += 1
                save("failures.json", failures)
                rate = added / max(time.time() - started, 1) * 3600
                print(f"{i + len(batch)}/{len(todo)} looked at, {added} added, "
                      f"{failed} failed, {rate:.0f} per hour", flush=True)
                if in_a_row >= STOP_AFTER_FAILURES:
                    print(f"{in_a_row} failures in a row, YouTube is probably blocking "
                          "downloads. Wait a few hours and run collect again.")
                    return
    finally:
        save("failures.json", failures)
        conn.close()


if __name__ == "__main__":
    commands = {"discover": discover, "report": report, "select": select, "collect": collect}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        print("Usage: python src/bulk_collect.py " + "|".join(commands))
        sys.exit(1)
    commands[sys.argv[1]]()
