"""A6 indexing (offline).

Index structures built from chunks (BM25 index, vector index).

The retriever in online/retrieval owns its index and builds it through its
``index(chunks[, vectors=...])`` method; the data structures live here.
"""
