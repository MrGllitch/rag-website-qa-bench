"""Baseline extraction: HTML -> plain text, no structure kept.

Only script/style/noscript/template are removed; navigation, headers and footers
stay in, exactly like a naive ``get_text`` pipeline. HTML-aware extractors are
separate components that this baseline is compared against.
"""

from __future__ import annotations

import re

from bs4 import BeautifulSoup

from rwqa.registry import register
from rwqa.types import Document, Page

_WS = re.compile(r"[ \t\r\f\v]+")
_NL = re.compile(r"\n{3,}")


def html_to_plain_text(html: str) -> str:
    soup = BeautifulSoup(html or "", "lxml")
    for tag in soup(["script", "style", "noscript", "template"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    lines = (_WS.sub(" ", line).strip() for line in text.splitlines())
    text = "\n".join(line for line in lines if line)
    return _NL.sub("\n\n", text)


@register("extraction", "plain_text")
class PlainTextExtractor:
    def __init__(self) -> None:
        pass

    def extract(self, page: Page, doc_id: str) -> Document:
        return Document(
            doc_id=doc_id,
            url=page.url,
            title=page.title,
            text=html_to_plain_text(page.html),
            meta={"last_modified": page.last_modified},
        )
