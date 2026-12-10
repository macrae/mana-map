# Canned agent replies

What a sub-agent handed back, saved as it would arrive, so a test can run a whole Jarvis
loop (route, reply, check, record) with no model. `tests/kit/agents.py` loads them;
`tests/test_agent_loop.py` drives them over the fixture bench (`tests/fixtures/decks/`).

Each loop has a reply that is sound, one that breaks its checker's rule, and one that is
not what was asked for at all. Card names are real and are in (or out of) the fixture list
on purpose; change the list and these change with it.
