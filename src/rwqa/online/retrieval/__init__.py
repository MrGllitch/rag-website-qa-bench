"""B4 retrieval (online).

Find candidate chunks for the query: BM25, dense, hybrid, metadata filter, agentic.

Contract:  index(chunks[, vectors=...]) -> None     (called by offline step A6)
           search(query[, vector=...])   -> list[ScoredChunk]
"""
