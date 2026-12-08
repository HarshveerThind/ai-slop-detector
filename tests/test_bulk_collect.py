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


def test_collect_counts_failures_per_run_and_gives_up_after_max_tries(tmp_path, monkeypatch):
    import sqlite3

    from init_db import init_db

    db = tmp_path / "v.db"
    monkeypatch.setattr(bc, "BULK_DIR", tmp_path)
    monkeypatch.setattr(bc, "DB_PATH", db)
    monkeypatch.setattr(bc, "init_db", lambda quiet=True: init_db(db, quiet=True))
    monkeypatch.setattr(bc, "PAUSE_SECONDS", (0, 0))

    def fake_media(row):
        if row["video_id"].startswith("bad"):
            raise RuntimeError("This video is not available")
        return {**row, "audio_path": "a.wav"}

    monkeypatch.setattr(bc, "collect_media", fake_media)
    rows = [row("good1", "C1"), row("bad1", "C2"), row("good2", "C3")]
    for r in rows:
        r.update({"disclosure_flag": 0, "tags": "[]"})
    bc.save("selected.json", [{"row": r, "source": "yt8m_real", "label": 0} for r in rows])

    bc.collect()
    conn = sqlite3.connect(db)
    assert sorted(v for (v,) in conn.execute("SELECT video_id FROM videos")) == ["good1", "good2"]
    assert conn.execute("SELECT DISTINCT source, label FROM videos").fetchall() == [("yt8m_real", 0)]
    assert bc.load("failures.json") == {"bad1": 1}
    bc.collect()          # second run tries bad1 once more
    assert bc.load("failures.json") == {"bad1": 2}
    bc.collect()          # third run gives up on it
    assert bc.load("failures.json") == {"bad1": 2}


def test_collect_stops_on_a_long_failure_streak(tmp_path, monkeypatch, capsys):
    from init_db import init_db

    db = tmp_path / "v.db"
    monkeypatch.setattr(bc, "BULK_DIR", tmp_path)
    monkeypatch.setattr(bc, "DB_PATH", db)
    monkeypatch.setattr(bc, "init_db", lambda quiet=True: init_db(db, quiet=True))
    monkeypatch.setattr(bc, "PAUSE_SECONDS", (0, 0))
    monkeypatch.setattr(bc, "STOP_AFTER_FAILURES", 3)
    monkeypatch.setattr(bc, "collect_media", lambda r: (_ for _ in ()).throw(RuntimeError("Sign in to confirm you're not a bot")))
    rows = [row(f"v{i:03d}", f"C{i}") for i in range(120)]
    bc.save("selected.json", [{"row": r, "source": "slop_shorts", "label": 1} for r in rows])
    bc.collect()
    assert "blocking" in capsys.readouterr().out
    assert bc.load("failures.json") == {}     # blocks are not held against the videos


def test_discover_looks_at_only_a_few_new_files_per_run(tmp_path, monkeypatch):
    monkeypatch.setattr(bc, "BULK_DIR", tmp_path)
    monkeypatch.setattr(bc, "get_client", lambda: None)
    monkeypatch.setattr(bc, "discover_ai", lambda yt: None)
    monkeypatch.setattr(bc, "FILES_PER_RUN", 2)
    bc.save("ai_candidates.json", [row(f"a{i}", f"A{i}") for i in range(50)])
    bc.save(f"real_{bc.REAL_YT8M_FILES[0]}.json", [])   # done on an earlier day
    looked_at = []

    def fake_file(yt, name):
        looked_at.append(name)
        bc.save(f"real_{name}.json", [])

    monkeypatch.setattr(bc, "discover_real_file", fake_file)
    bc.discover()
    assert looked_at == bc.REAL_YT8M_FILES[1:3]
    bc.discover()   # the next day carries on
    assert looked_at == bc.REAL_YT8M_FILES[1:5]
