"""A1 source (offline).

Get the pages of a website (sitemap, product feed, JS rendering).

On CRAG the pages come with the question, so this step is skipped there.

Contract:  fetch(question) -> list[Page]

Planned (see README "Next steps"): ``sitemap.py`` reads a sitemap.xml, respects
robots.txt, rate-limits and stores a dated snapshot in ``data/sites/<domain>/<date>/``.
For a real site the index is then built once per site, not once per question.
"""
