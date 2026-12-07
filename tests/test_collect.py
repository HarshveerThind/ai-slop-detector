import pytest

from collect import extract_video_id, parse_duration

VIDEO_ID = "dQw4w9WgXcQ"


@pytest.mark.parametrize("url", [
    VIDEO_ID,
    f"  {VIDEO_ID}  ",
    f"https://www.youtube.com/watch?v={VIDEO_ID}",
    f"https://youtube.com/watch?v={VIDEO_ID}",
    f"https://m.youtube.com/watch?v={VIDEO_ID}",
    f"https://music.youtube.com/watch?v={VIDEO_ID}",
    f"https://www.youtube.com/watch?v={VIDEO_ID}&list=PLabc&index=2",
    f"https://www.youtube.com/watch?list=PLabc&v={VIDEO_ID}",
    f"https://youtu.be/{VIDEO_ID}",
    f"https://youtu.be/{VIDEO_ID}?t=30",
    f"https://www.youtube.com/shorts/{VIDEO_ID}",
    f"https://www.youtube.com/embed/{VIDEO_ID}",
    f"https://www.youtube.com/live/{VIDEO_ID}",
])
def test_extract_video_id(url):
    assert extract_video_id(url) == VIDEO_ID


@pytest.mark.parametrize("url", [
    "",
    "not a link",
    "https://www.youtube.com/watch",
    "https://www.youtube.com/watch?v=short",
    "https://www.youtube.com/@somechannel",
    f"https://vimeo.com/{VIDEO_ID}",
])
def test_extract_video_id_rejects_bad_links(url):
    with pytest.raises(ValueError):
        extract_video_id(url)


@pytest.mark.parametrize("iso, seconds", [
    ("PT45S", 45),
    ("PT3M", 180),
    ("PT1H2M3S", 3723),
    ("PT1H", 3600),
    ("P1DT1S", 86401),
    ("P0D", 0),
    ("", 0),
    (None, 0),
    ("garbage", 0),
])
def test_parse_duration(iso, seconds):
    assert parse_duration(iso) == seconds


def api_item(video_id, channel_id, duration="PT45S"):
    return {
        "id": video_id,
        "snippet": {"channelId": channel_id, "channelTitle": "Chan", "title": "T",
                    "description": "D", "tags": ["a"], "publishedAt": "2026-01-01T00:00:00Z",
                    "thumbnails": {"high": {"url": "h"}, "maxres": {"url": "m"}}},
        "statistics": {"viewCount": "10", "likeCount": "2"},
        "contentDetails": {"duration": duration},
        "status": {"containsSyntheticMedia": True},
    }


class FakeYouTube:
    """Answers videos().list and channels().list like the real client, and
    records how many IDs each call asked for."""

    def __init__(self, items, channels):
        self.items, self.channel_items, self.calls = items, channels, []

    def _list(self, kind, pool):
        outer = self

        class Request:
            def __init__(self, ids):
                self.ids = ids

            def execute(self, num_retries=0):
                outer.calls.append((kind, len(self.ids)))
                return {"items": [pool[i] for i in self.ids if i in pool]}

        class Resource:
            def list(self, part, id):
                return Request(id.split(","))
        return Resource()

    def videos(self):
        return self._list("videos", self.items)

    def channels(self):
        return self._list("channels", self.channel_items)


def test_video_row_reads_every_field():
    from collect import video_row

    channel = {"snippet": {"publishedAt": "2020-01-01T00:00:00Z"},
               "statistics": {"videoCount": "7", "subscriberCount": "99",
                              "hiddenSubscriberCount": False}}
    row = video_row(api_item("v1", "c1"), channel)
    assert row["video_id"] == "v1" and row["channel_id"] == "c1"
    assert row["duration_seconds"] == 45 and row["view_count"] == 10
    assert row["like_count"] == 2 and row["comment_count"] is None
    assert row["disclosure_flag"] == 1 and row["tags"] == '["a"]'
    assert row["channel_video_count"] == 7 and row["channel_subs"] == 99
    assert row["_thumb_url"] == "m"
    hidden = video_row(api_item("v1", "c1"), {"statistics": {"subscriberCount": "5",
                                                             "hiddenSubscriberCount": True}})
    assert hidden["channel_subs"] is None and hidden["channel_created_at"] is None


def test_fetch_metadata_batch_asks_50_at_a_time_and_skips_missing():
    from collect import fetch_metadata_batch

    ids = [f"v{i:010d}" for i in range(120)]
    items = {v: api_item(v, f"c{i % 3}") for i, v in enumerate(ids) if i != 5}
    channels = {f"c{i}": {"id": f"c{i}", "statistics": {"subscriberCount": str(i)}}
                for i in range(3)}
    yt = FakeYouTube(items, channels)
    rows = fetch_metadata_batch(ids, yt)
    assert len(rows) == 119 and ids[5] not in rows
    assert rows[ids[4]]["channel_subs"] == 1
    assert yt.calls == [("videos", 50), ("videos", 50), ("videos", 20), ("channels", 3)]


def test_insert_row_stores_labels_source_and_split(tmp_path):
    import sqlite3

    import collect
    from init_db import init_db

    db = tmp_path / "v.db"
    init_db(db, quiet=True)
    conn = sqlite3.connect(db)
    row = {k: v for k, v in collect.video_row(api_item("v1", "c1"), {}).items()
           if not k.startswith("_")}
    collect.insert_row(conn, row, {"label": 1, "ai_visuals": 1}, "slop_shorts")
    got = conn.execute("SELECT label, ai_visuals, ai_voice, source, split, collected_at "
                       "FROM videos").fetchone()
    assert got[:4] == (1, 1, None, "slop_shorts")
    assert got[4] in ("train", "test") and got[5]


def test_init_db_backfills_source_as_hand_on_old_tables(tmp_path):
    import sqlite3

    from init_db import init_db

    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE videos (video_id TEXT PRIMARY KEY, label INTEGER)")
    conn.execute("INSERT INTO videos VALUES ('old', 0)")
    conn.commit()
    conn.close()
    init_db(db, quiet=True)
    init_db(db, quiet=True)    # second run changes nothing
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT source FROM videos").fetchall() == [("hand",)]
