import io
import struct

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

import visual_probe
from features import EMBEDDING_COLUMNS, EMBEDDING_SIZE


def png_bytes(size, color):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.mark.parametrize("size", [(512, 512), (2048, 1024), (300, 900)])
def test_youtube_like_makes_youtube_sized_jpegs(size):
    seen = set()
    for seed in range(40):
        out = visual_probe.youtube_like(Image.new("RGB", size, "white"), np.random.default_rng(seed))
        assert out.mode == "RGB"
        seen.add(out.size)
    assert seen == {(480, 360), (1280, 720)}


def test_frames_get_black_bars_like_youtube():
    sizes = {}
    for seed in range(40):
        out = visual_probe.youtube_like(Image.new("RGB", (512, 512), "white"), np.random.default_rng(seed))
        if out.size == (480, 360):
            pixels = np.asarray(out.convert("L"), dtype=float)
            top_bar = pixels[:30].mean() < 10
            side_bar = pixels[:, :100].mean() < 10
            sizes["top" if top_bar else "side" if side_bar else "none"] = True
    assert sizes.keys() == {"top", "side"}


def tfrecord(records):
    out = b""
    for data in records:
        out += struct.pack("<Q", len(data)) + b"\0" * 4 + data + b"\0" * 4
    return out


def test_yt8m_codes_reads_every_record():
    example = lambda code: (b"\n\x14\n\x12\n\x02id\x12\x08\n\x06\n\x04" + code.encode()
                            + b"\n\x06labels\x12\x03\x1a\x01\x05")
    data = tfrecord([example("Ab12"), b"no id here", example("Zz-_")])
    assert visual_probe.yt8m_codes(data) == ["Ab12", "Zz-_"]


def test_youtube_id_parses_the_lookup(monkeypatch):
    monkeypatch.setattr(visual_probe, "fetch", lambda url: b'i("Ab12","dQw4w9WgXcQ");')
    assert visual_probe.youtube_id("Ab12") == "dQw4w9WgXcQ"
    monkeypatch.setattr(visual_probe, "fetch", lambda url: None)
    assert visual_probe.youtube_id("Ab12") is None


def test_youtube_images_skips_missing_and_placeholder_images(monkeypatch):
    def jpeg(size):
        buffer = io.BytesIO()
        Image.new("RGB", size, "green").save(buffer, format="JPEG")
        return buffer.getvalue()

    served = {"hq1": jpeg((480, 360)), "hq2": jpeg((120, 90)), "hq3": None,
              "maxresdefault": jpeg((640, 480))}
    monkeypatch.setattr(visual_probe, "fetch",
                        lambda url: served[url.rsplit("/", 1)[1].removesuffix(".jpg")])
    images = visual_probe.youtube_images("dQw4w9WgXcQ")
    assert [image.size for image in images] == [(480, 360), (1280, 720)]

    monkeypatch.setattr(visual_probe, "fetch", lambda url: None)    # a deleted video
    assert visual_probe.youtube_images("dQw4w9WgXcQ") == []


def test_video_frames_takes_three_frames(tmp_path):
    import subprocess

    video = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    "testsrc=size=832x480:rate=16:duration=5.0625", "-pix_fmt", "yuv420p",
                    str(video)], check=True)
    frames = visual_probe.video_frames(video)
    assert [frame.size for frame in frames] == [(832, 480)] * 3


def test_center_crop_keeps_the_aspect():
    cropped = visual_probe.center_crop(Image.new("RGB", (512, 512)), 16 / 9)
    assert cropped.size == (512, 288)
    cropped = visual_probe.center_crop(Image.new("RGB", (512, 512)), 9 / 16)
    assert cropped.size == (288, 512)


def test_holdout_is_stable_and_about_a_fifth():
    keys = [f"gen:{i}" for i in range(4000)]
    assert [visual_probe.in_holdout(k) for k in keys] == [visual_probe.in_holdout(k) for k in keys]
    assert 0.17 < np.mean([visual_probe.in_holdout(k) for k in keys]) < 0.23


def test_build_one_embeds_skips_broken_images_and_deletes_download(tmp_path, monkeypatch):
    download = tmp_path / "download" / "data" / "x.parquet"
    download.parent.mkdir(parents=True)
    table = pa.table({
        "image_data": [png_bytes((512, 512), "red"), b"not an image", png_bytes((64, 64), "blue")],
        "label": ["1", "1", "0"],
        "model_name": ["MidjourneyV6_1", "MidjourneyV6_1", None],
        "subset": ["Commercial", "Commercial", None],
        "real_source": [None, None, "LAION"],
    })
    pq.write_table(table, download)

    monkeypatch.setattr(visual_probe, "EMBEDDING_DIR", tmp_path / "embeddings")
    monkeypatch.setattr(visual_probe, "embed_images",
                        lambda images: np.ones((len(images), EMBEDDING_SIZE), dtype=np.float32))
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: str(download))

    visual_probe.build_one("repo", "data/x.parquet")
    out = pd.read_parquet(tmp_path / "embeddings" / "x.parquet")
    assert list(out["label"]) == [1, 0]                  # the broken image is skipped
    assert list(out["model_name"]) == ["MidjourneyV6_1", ""]
    assert list(out["real_source"]) == ["", "LAION"]
    assert list(out.columns[5:]) == EMBEDDING_COLUMNS
    assert not download.exists()                         # the download is deleted

    visual_probe.build_one("repo", "data/x.parquet")    # second run is skipped
