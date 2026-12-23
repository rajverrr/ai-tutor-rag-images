"""Unit tests for sentence-aware chunking, headings, overlap, and page metadata."""

from app import chunker


def test_chunk_pages_respects_headings_and_overlap():
    pages = [
        {
            "page": 1,
            "text": "\n".join(
                [
                    "11.1 Production of Sound",
                    "Sound is produced by vibrating objects. " * 20,
                    "When you pluck a stretched rubber band, it vibrates rapidly. " * 10,
                    "11.2 Propagation of Sound",
                    "Sound needs a material medium like air, water, or steel to travel. " * 12,
                ]
            ),
        }
    ]
    chunks = chunker.chunk_pages(pages, target_words=80, overlap_words=20)
    assert len(chunks) >= 3
    sections = {c["section"] for c in chunks}
    assert "11.1 Production of Sound" in sections
    assert "11.2 Propagation of Sound" in sections
    # Verify sequential chunk IDs and no empty text.
    assert [c["id"] for c in chunks] == [f"c{i:03d}" for i in range(len(chunks))]
    assert all(c["pages"] == [1] for c in chunks)
    # Consecutive chunks inside 11.1 should overlap on the tail sentence.
    first_two = [c for c in chunks if c["section"] == "11.1 Production of Sound"]
    assert len(first_two) >= 2
    assert any(
        sent.strip() in first_two[1]["text"]
        for sent in first_two[0]["text"].split(".")
        if len(sent.strip()) > 20
    )


def test_chunk_pages_handles_long_runon_line():
    long_line = " ".join(f"word{i}" for i in range(320))
    chunks = chunker.chunk_pages([{"page": 2, "text": long_line}], target_words=100, overlap_words=20)
    assert len(chunks) >= 3
    assert all(len(c["text"].split()) <= 140 for c in chunks)


def test_chunk_pages_drops_tiny_fragments():
    pages = [{"page": 1, "text": "Too short to keep."}]
    assert chunker.chunk_pages(pages, target_words=140, overlap_words=30) == []
