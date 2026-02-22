"""
Unit tests for transcribe.py helper functions.
Focus on pure logic that doesn't require mlx-whisper or VAD models.
"""
import pytest
from src.transcribe import _remap_ts, _JA_CHAR_RE, _build_vad_filter, _build_offsets, SILENCE_GAP


# ---------------------------------------------------------------------------
# _remap_ts
# ---------------------------------------------------------------------------

OFFSETS = [
    (0.0, 100.0),   # chunk 0: filtered 0-5s → original 100-105s
    (5.0, 200.0),   # chunk 1: filtered 5-8s → original 200-203s
    (8.0, 500.0),   # chunk 2: filtered 8+s  → original 500+s
]


def test_remap_ts_returns_float():
    result = _remap_ts(1.0, OFFSETS)
    assert isinstance(result, float)


def test_remap_ts_first_chunk():
    assert _remap_ts(0.0, OFFSETS) == pytest.approx(100.0)
    assert _remap_ts(2.5, OFFSETS) == pytest.approx(102.5)
    assert _remap_ts(4.9, OFFSETS) == pytest.approx(104.9)


def test_remap_ts_second_chunk():
    assert _remap_ts(5.0, OFFSETS) == pytest.approx(200.0)
    assert _remap_ts(6.0, OFFSETS) == pytest.approx(201.0)
    assert _remap_ts(7.9, OFFSETS) == pytest.approx(202.9)


def test_remap_ts_third_chunk():
    assert _remap_ts(8.0, OFFSETS) == pytest.approx(500.0)
    assert _remap_ts(10.0, OFFSETS) == pytest.approx(502.0)


def test_remap_ts_beyond_offsets():
    # 超出所有 chunk 範圍，回傳原值
    result = _remap_ts(999.0, OFFSETS)
    assert isinstance(result, float)


def test_remap_ts_empty_offsets():
    # 空 offsets 不應呼叫（但確保不會炸）
    result = _remap_ts(5.0, [])
    assert result == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# 時間戳膨脹偵測邏輯（inline，與 transcribe() 內邏輯一致）
# ---------------------------------------------------------------------------

def _should_drop(filtered_dur: float, remapped_dur: float) -> bool:
    return remapped_dur - filtered_dur > 2.0 and remapped_dur > filtered_dur * 3


def test_inflation_normal():
    # 正常 segment，不過濾
    assert not _should_drop(2.0, 2.5)
    assert not _should_drop(2.0, 4.0)


def test_inflation_adjacent_chunks():
    # 相鄰 chunk gap ~1001ms，不應過濾
    assert not _should_drop(2.0, 3.0)   # 差 1s < 2s threshold


def test_inflation_problematic():
    # 402 秒的異常 case，必須過濾
    assert _should_drop(2.0, 402.0)


def test_inflation_borderline():
    # 差距剛好超過 2s 但比值未達 3x
    assert not _should_drop(5.0, 8.0)   # 差 3s > 2s，但 8/5 = 1.6x < 3x


def test_inflation_high_ratio_small_diff():
    # 差距小但比值高（短 segment 跨小 gap）
    assert not _should_drop(0.1, 0.5)   # 差 0.4s < 2s → 不過濾


# ---------------------------------------------------------------------------
# 日語字元過濾
# ---------------------------------------------------------------------------

def test_ja_filter_hiragana():
    assert _JA_CHAR_RE.search("おはよう")


def test_ja_filter_katakana():
    assert _JA_CHAR_RE.search("アイウエオ")


def test_ja_filter_kanji():
    assert _JA_CHAR_RE.search("日本語")


def test_ja_filter_english_only():
    assert not _JA_CHAR_RE.search("Flug")
    assert not _JA_CHAR_RE.search("makers")
    assert not _JA_CHAR_RE.search("!")


def test_ja_filter_mixed():
    # 含日語字元就保留
    assert _JA_CHAR_RE.search("Hello世界")


# ---------------------------------------------------------------------------
# _build_vad_filter
# ---------------------------------------------------------------------------

MERGED_1 = [(10.0, 15.0)]
MERGED_2 = [(10.0, 15.0), (30.0, 35.0)]
MERGED_3 = [(10.0, 15.0), (30.0, 35.0), (60.0, 65.0)]
SR = 16000


def test_build_filter_single_chunk_no_silence():
    filt, inputs = _build_vad_filter(MERGED_1, SR)
    assert "[sil0]" not in filt
    assert "aevalsrc" not in filt
    assert "[s0]" in filt


def test_build_filter_two_chunks_has_silence():
    filt, inputs = _build_vad_filter(MERGED_2, SR)
    assert "aevalsrc=0:s=16000" in filt
    assert "[sil0]" in filt
    # 最後一個 chunk 後不應有靜音
    assert "[sil1]" not in filt


def test_build_filter_three_chunks_silence_count():
    filt, inputs = _build_vad_filter(MERGED_3, SR)
    assert "[sil0]" in filt
    assert "[sil1]" in filt
    assert "[sil2]" not in filt


def test_build_filter_concat_n_matches_inputs():
    filt, inputs = _build_vad_filter(MERGED_3, SR)
    n = len(inputs)
    assert f"concat=n={n}:v=0:a=1[out]" in filt


def test_build_filter_sample_rate_embedded():
    filt, _ = _build_vad_filter(MERGED_2, 44100)
    assert "s=44100" in filt


# ---------------------------------------------------------------------------
# _build_offsets
# ---------------------------------------------------------------------------

def test_build_offsets_single_chunk():
    offsets = _build_offsets([(10.0, 15.0)])
    assert len(offsets) == 1
    assert offsets[0] == pytest.approx((0.0, 10.0))


def test_build_offsets_two_chunks_gap():
    offsets = _build_offsets([(10.0, 15.0), (30.0, 35.0)])
    assert len(offsets) == 2
    assert offsets[0] == pytest.approx((0.0, 10.0))
    # chunk0 duration=5s + SILENCE_GAP
    assert offsets[1] == pytest.approx((5.0 + SILENCE_GAP, 30.0))


def test_build_offsets_three_chunks():
    offsets = _build_offsets([(10.0, 15.0), (30.0, 35.0), (60.0, 65.0)])
    assert offsets[0] == pytest.approx((0.0, 10.0))
    assert offsets[1] == pytest.approx((5.0 + SILENCE_GAP, 30.0))
    assert offsets[2] == pytest.approx((10.0 + 2 * SILENCE_GAP, 60.0))


def test_build_offsets_remap_consistency():
    # offset 建好後，_remap_ts 應正確映射回原始時間
    merged = [(100.0, 105.0), (200.0, 203.0)]
    offsets = _build_offsets(merged)
    # chunk0: filtered 0~5s → original 100~105s
    assert _remap_ts(0.0, offsets) == pytest.approx(100.0)
    assert _remap_ts(2.5, offsets) == pytest.approx(102.5)
    # chunk1: filtered (5+SILENCE_GAP)~(8+SILENCE_GAP)s → original 200~203s
    chunk1_start = 5.0 + SILENCE_GAP
    assert _remap_ts(chunk1_start, offsets) == pytest.approx(200.0)
    assert _remap_ts(chunk1_start + 1.5, offsets) == pytest.approx(201.5)
