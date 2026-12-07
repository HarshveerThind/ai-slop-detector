import numpy as np
import pandas as pd
import pytest

import voice_probe as vp
from config import SAMPLE_RATE


def power(x):
    return float(np.mean(np.asarray(x, dtype=float) ** 2))


def test_mix_hits_the_signal_to_noise_ratio_and_loops_short_backgrounds():
    rng = np.random.default_rng(0)
    speech = rng.normal(0, 0.1, SAMPLE_RATE).astype(np.float32)
    background = rng.normal(0, 0.3, SAMPLE_RATE // 4).astype(np.float32)
    out = vp.mix(speech, background, 10.0, offset=100)
    assert out.shape == speech.shape and out.dtype == np.float32
    bed = out - speech
    assert 10 * np.log10(power(speech) / power(bed)) == pytest.approx(10.0, abs=0.01)


def test_mix_with_silent_background_leaves_speech_alone():
    speech = np.ones(100, dtype=np.float32) * 0.1
    assert np.array_equal(vp.mix(speech, np.zeros(50, dtype=np.float32), 10, 0), speech)


def test_mix_never_clips():
    speech = np.ones(100, dtype=np.float32) * 0.9
    out = vp.mix(speech, np.ones(100, dtype=np.float32), 0.0, 0)
    assert np.abs(out).max() <= 1.0


def test_read_16k_resamples_downmixes_and_skips_silence(tmp_path):
    import soundfile as sf

    t = np.arange(24_000) / 24_000
    stereo = np.stack([np.sin(2 * np.pi * 440 * t)] * 2, axis=1) * 0.5
    sf.write(tmp_path / "a.wav", stereo, 24_000)
    audio = vp.read_16k(tmp_path / "a.wav")
    assert audio.ndim == 1 and len(audio) == SAMPLE_RATE and audio.dtype == np.float32
    sf.write(tmp_path / "quiet.wav", np.zeros(1000), 16_000)
    assert vp.read_16k(tmp_path / "quiet.wav") is None
    (tmp_path / "bad.wav").write_bytes(b"nope")
    assert vp.read_16k(tmp_path / "bad.wav") is None


def test_first_window_is_five_seconds_at_most():
    assert len(vp.first_window(np.zeros(SAMPLE_RATE * 9))) == SAMPLE_RATE * 5
    assert len(vp.first_window(np.zeros(100))) == 100


def test_mlaad_folders_label_ai_by_system_and_real_by_folder(tmp_path, monkeypatch):
    for folder in ("fake/en/SysA", "fake/de/SysA", "fake/en/SysB", "original/en_US/book1"):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "x.wav").write_bytes(b"")
    monkeypatch.setattr(vp, "MLAAD_DIR", tmp_path)
    names = [(name, label) for name, label, _ in vp.mlaad_folders()]
    assert names == [("de/SysA", 1), ("en/SysA", 1), ("en/SysB", 1), ("real/en_US/book1", 0)]


def test_holdout_folds_never_split_a_group():
    data = pd.DataFrame({"label": [1, 1, 1, 0, 0, 0, 1, 0, 1, 0] * 3,
                         "group": [f"g{i % 7}" for i in range(30)]})
    for fit_idx, score_idx in vp.holdout_folds(data):
        assert not set(data["group"].iloc[fit_idx]) & set(data["group"].iloc[score_idx])


@pytest.mark.parametrize("name, book", [
    ("dorothy_and_wizard_oz_01_f000006", "dorothy_and_wizard_oz"),
    ("jane_eyre_f000123", "jane_eyre"),
    ("wives_and_daughters_12_f000001", "wives_and_daughters"),
])
def test_book_of(name, book, tmp_path):
    assert vp.book_of(tmp_path / f"{name}.wav") == book
