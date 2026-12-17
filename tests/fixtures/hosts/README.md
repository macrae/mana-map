# Host lists for model tests

A goldfish model test needs a real-sized deck to run in: it puts a card in, measures, and
compares with the same slot blank. These are frozen lists for that, so the result moves
when the MODEL moves and never when the pilot changes a deck.

- `dragons/`: the five-colour Dragons list as it stood before v1.4.0 (2026-12-10).
- `dinos/`: the Naya Dinosaurs list as it stood before v1.3.0 (2026-12-10).
- `meren/`: the Meren of Clan Nel Toth list as it stood before v1.1.0 (2026-12-16): five assembled
  infinites (Blasting Station's), Hangarback Walker, Fell Stinger, Nyx Weaver.

Each holds `cards.json` and the `goldfish_targets.json` it was declared with. `kit.hosts.host(name)`
returns both; `kit.hosts.swap(doc, out, in_)` puts a card from the dump in a slot. A test reading damage by turn ten off a host needs `uncapped_damage` (conftest): the
hosts kill by turn eight, so both arms of a damage comparison otherwise read 40.

They are not on the fixture bench and no page test reads them.
