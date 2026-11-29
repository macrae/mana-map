"""The custom-card studio: design, verify, illustrate and print a PRIVATE card set.

A set lives in `private/<set>/` (gitignored — the repo is public and Pages-served,
and a family set carries names, places and faces). This package is the only code
that reads it; nothing in `manamap.pilot`, card search or the builder may, and
`tests/test_studio_isolation.py` holds that. The isolation is one-way: the studio
reads the real corpus (through `card_pool`) to verify a reskinned card's text.
"""
