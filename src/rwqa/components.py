"""Import every component module so it registers itself."""

from rwqa.chunking import fixed  # noqa: F401
from rwqa.extraction import plain_text  # noqa: F401
from rwqa.generation import generator  # noqa: F401
from rwqa.retrieval import bm25  # noqa: F401
