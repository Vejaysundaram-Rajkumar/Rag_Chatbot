import pytest

from ingest import split_into_chunks


def test_short_text_is_one_chunk():
    assert split_into_chunks("hello world", 100, 20) == ["hello world"]


def test_chunks_are_not_empty_and_respect_size():
    result = split_into_chunks("word " * 500, 200, 40)
    assert result and all(piece and len(piece) <= 200 for piece in result)


def test_overlap_repeats_text():
    text = " ".join(f"w{i}" for i in range(200))
    result = split_into_chunks(text, 100, 30)
    assert result[0][-15:] in result[1]


def test_bad_overlap_raises():
    with pytest.raises(ValueError):
        split_into_chunks("some text", 50, 60)


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (10, -1), (10, 10)],
)
def test_invalid_chunk_settings_raise(chunk_size, overlap):
    with pytest.raises(ValueError):
        split_into_chunks("some text", chunk_size, overlap)
