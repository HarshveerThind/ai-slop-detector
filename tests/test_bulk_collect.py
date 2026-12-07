import random

import pytest

import bulk_collect as bc


def row(video_id, channel_id, subs=500, duration=30, title="", description=""):
    return {"video_id": video_id, "channel_id": channel_id, "channel_subs": subs,
            "duration_seconds": duration, "title": title, "description": description,
            "published_at": "2025-06-01T00:00:00Z"}


@pytest.mark.parametrize("subs, expected", [
    (None, "hidden"), (0, "<1k"), (999, "<1k"), (1_000, "1k-10k"),
    (99_999, "10k-100k"), (100_000, "100k-1M"), (5_000_000, "1M+"),
])
def test_subs_bin(subs, expected):
    assert bc.subs_bin(subs) == expected


def test_uploads_playlist():
    assert bc.uploads_playlist("UCabc123") == "UUabc123"


@pytest.mark.parametrize("duration, short", [(0, False), (None, False), (59, True),
                                             (180, True), (181, False)])
def test_is_short(duration, short):
    assert bc.is_short(row("v", "c", duration=duration)) is short


@pytest.mark.parametrize("title, description, mentions", [
    ("My AI cat", "", True),
    ("cat", "made with Sora", True),
    ("cat", "made with sora-2 and veo", True),
    ("Fair play", "said the maid", False),     # "ai" inside words does not count
    ("Kailua beach day", "", False),
])
def test_mentions_ai(title, description, mentions):
    assert bc.mentions_ai(row("v", "c", title=title, description=description)) is mentions


def test_match_channels_gives_equal_counts_per_size_bucket():
    ai = bc.channels_of([row(f"a{i}", f"A{i}", subs=s) for i, s in
                         enumerate([10, 20, 30, 5_000, 2_000_000, None])])
    real = bc.channels_of([row(f"r{i}", f"R{i}", subs=s) for i, s in
                           enumerate([40, 6_000, 7_000, 8_000, 3_000_000, 4_000_000])])
    ai_pick, real_pick = bc.match_channels(ai, real, random.Random(0), by_size=True)
    bins = lambda picks, chans: sorted(chans[c]["bin"] for c in picks)
    assert bins(ai_pick, ai) == bins(real_pick, real) == ["1M+", "1k-10k", "<1k"]


def test_select_alternates_sides_and_caps_videos_per_channel(tmp_path, monkeypatch):
    monkeypatch.setattr(bc, "BULK_DIR", tmp_path)
    monkeypatch.setattr(bc, "channels_in_db", lambda: {"A0"})
    ai = [row(f"a{c}{v}", f"A{c}") for c in range(4) for v in range(5)]
    real = [row(f"r{c}{v}", f"R{c}") for c in range(5) for v in range(2)]
    bc.save("ai_candidates.json", ai)
    bc.save(f"real_{bc.REAL_YT8M_FILES[0]}.json", real)
    bc.select()
    selected = bc.load("selected.json")
    labels = [s["label"] for s in selected]
    assert labels[:12] == [1, 0] * 6                     # alternates while both last
    assert all(s["row"]["channel_id"] != "A0" for s in selected)   # already in the DB
    per_channel = {}
    for s in selected:
        per_channel[s["row"]["channel_id"]] = per_channel.get(s["row"]["channel_id"], 0) + 1
    assert max(per_channel.values()) <= bc.VIDEOS_PER_CHANNEL
    assert sum(1 for c in per_channel if c.startswith("A")) == 3
    assert sum(1 for c in per_channel if c.startswith("R")) == 3
    assert all(s["source"] == ("slop_shorts" if s["label"] else "yt8m_real") for s in selected)


@pytest.mark.parametrize("published, inside", [
    ("2023-12-31T23:59:59Z", False), ("2024-01-01T00:00:00Z", True),
    ("2026-02-14T10:00:00Z", True), ("2026-11-01T00:00:00Z", False), (None, False),
])
def test_in_window(published, inside):
    assert bc.in_window({"published_at": published}) is inside


def test_match_channels_without_size_takes_equal_counts_from_each_side():
    ai = bc.channels_of([row(f"a{i}", f"A{i}", subs=10) for i in range(6)])
    real = bc.channels_of([row(f"r{i}", f"R{i}", subs=10 ** 6) for i in range(4)])
    ai_pick, real_pick = bc.match_channels(ai, real, random.Random(0), by_size=False)
    assert len(ai_pick) == len(real_pick) == 4
    assert len(set(ai_pick)) == 4 and set(real_pick) == set(real)
