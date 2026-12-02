"""B2 query_transform (online).

Rewrite, split or expand the query before search (one-shot rewrite, HyDE, multi-query,
filter extraction).

Contract:  transform(query) -> (query, Usage | None)
"""
