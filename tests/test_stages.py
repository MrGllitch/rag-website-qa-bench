from rwqa.offline.chunking.fixed import FixedChunker
from rwqa.offline.extraction.plain_text import html_to_plain_text
from rwqa.online.retrieval.bm25 import BM25Retriever
from rwqa.types import Chunk, Document


def test_plain_text_drops_scripts_keeps_nav():
    text = html_to_plain_text("<html><script>evil()</script><nav>Menu</nav><p>Hello  world</p></html>")
    assert "evil" not in text
    assert "Menu" in text  # baseline keeps boilerplate on purpose
    assert "Hello world" in text


def test_fixed_chunker_sizes_and_overlap():
    doc = Document("d", "u", " ".join(str(i) for i in range(10)))
    chunks = FixedChunker(size_tokens=4, overlap_tokens=1).chunk(doc)
    assert [c.text for c in chunks] == ["0 1 2 3", "3 4 5 6", "6 7 8 9"]
    assert FixedChunker(size_tokens=4).chunk(Document("e", "u", "")) == []


def test_bm25_ranks_relevant_chunk_first():
    chunks = [
        Chunk("a", "d", "u", "returns are possible within 30 days"),
        Chunk("b", "d", "u", "shipping to slovakia costs 4.90 eur"),
        Chunk("c", "d", "u", "our shop sells shoes and bags"),
    ]
    r = BM25Retriever(top_k=2)
    r.index(chunks)
    hits = r.search("How much is shipping to Slovakia?")
    assert hits[0].chunk.chunk_id == "b"
    assert all(h.score > 0 for h in hits)
