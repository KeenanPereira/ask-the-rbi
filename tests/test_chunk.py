import pytest

from asktherbi.chunk import chunk_text


def words(n, prefix="w"):
    return " ".join(f"{prefix}{i}" for i in range(n))


def test_short_text_is_one_chunk():
    chunks = chunk_text("A short circular.\n\nTwo paragraphs.")
    assert len(chunks) == 1
    assert chunks[0].text == "A short circular.\nTwo paragraphs."


def test_empty_text_gives_no_chunks():
    assert chunk_text("  \n\n ") == []


def test_no_chunk_exceeds_target_plus_overlap():
    text = "\n\n".join(words(70, f"p{i}_") + "." for i in range(20))
    chunks = chunk_text(text, target_words=180, overlap_words=30)
    assert len(chunks) > 5
    assert max(c.n_words for c in chunks) <= 210
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_every_word_is_kept_in_order():
    text = "\n\n".join(words(70, f"p{i}_") for i in range(12))
    chunks = chunk_text(text, target_words=100, overlap_words=0)
    assert " ".join(c.text for c in chunks).split() == text.split()


def test_chunks_overlap_by_the_tail_of_the_previous_chunk():
    text = "\n\n".join(words(90, f"p{i}_") for i in range(6))
    chunks = chunk_text(text, target_words=100, overlap_words=20)
    for prev, cur in zip(chunks, chunks[1:]):
        assert cur.text.split()[:20] == prev.text.split()[-20:]


def test_paragraph_longer_than_target_is_split_at_sentences():
    para = " ".join(f"Sentence {i} has exactly six words." for i in range(60))  # 360 words
    chunks = chunk_text(para, target_words=100, overlap_words=0)
    assert len(chunks) >= 4
    assert all(c.n_words <= 100 for c in chunks)
    assert all(c.text.endswith("words.") for c in chunks)


def test_unpunctuated_wall_of_words_is_still_split():
    chunks = chunk_text(words(1000), target_words=180, overlap_words=30)
    assert max(c.n_words for c in chunks) <= 210
    assert len(chunks) >= 5


def test_overlap_must_be_smaller_than_target():
    with pytest.raises(ValueError):
        chunk_text("x", target_words=10, overlap_words=10)
