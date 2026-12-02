"""A5 embedding (offline).

Turn chunks into vectors. Only dense / hybrid retrieval needs it.

The same component also embeds the query in online step B3 (`query_embedding`),
so chunks and query always use the same model. Register it as
``@register("embedding", "<name>")``.

Contract:  embed_chunks(chunks) -> (vectors, Usage | None)
           embed_query(query)   -> (vector,  Usage | None)
"""
