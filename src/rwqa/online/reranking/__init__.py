"""B5 reranking (online).

Re-score the retrieved chunks with a stronger model (cross-encoder, LLM reranker).

Contract:  rerank(query, hits) -> (hits, Usage | None)
"""
