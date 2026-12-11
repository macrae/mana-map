# Host lists for model tests

A goldfish model test needs a real-sized deck to run in: it puts a card in, measures, and
compares with the same slot blank. These are frozen lists for that, so the result moves
when the MODEL moves and never when the pilot changes a deck.

- `dragons/`: the five-colour Dragons list as it stood before v1.4.0 (2026-12-10).
- `dinos/`: the Naya Dinosaurs list as it stood before v1.3.0 (2026-12-10).

Each holds `cards.json` and the `goldfish_targets.json` it was declared with. `kit.hosts.host(name)`
returns both. They are not on the fixture bench and no page test reads them.
