"""Import every component module so it registers itself.

One line per written component. Steps that are not written yet have a folder
(with a docstring that says how the component must look) but nothing to import.
"""

from rwqa.offline.chunking import fixed  # noqa: F401
from rwqa.offline.extraction import plain_text  # noqa: F401
from rwqa.online.generation import generator  # noqa: F401
from rwqa.online.retrieval import bm25  # noqa: F401
