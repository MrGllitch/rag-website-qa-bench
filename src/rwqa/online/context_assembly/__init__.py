"""B6 context_assembly (online).

Choose the final chunks: dedupe, expand to neighbours or parent, order, token budget.

Contract:  assemble(query, hits) -> list[ScoredChunk]
Without a component, the generator cuts the context at ``max_context_words``;
with one, the generator uses the assembled context as it is.
"""
