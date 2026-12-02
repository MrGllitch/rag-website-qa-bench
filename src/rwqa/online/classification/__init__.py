"""B1 classification (online).

Decide whether retrieval is needed at all, or which index to use.

Contract:  classify(query) -> (needs_retrieval: bool, Usage | None)
Runs before the offline phase. If it returns False, indexing and the retrieval steps
are skipped and the generator answers closed-book (``closed_book_prompt``).
"""
