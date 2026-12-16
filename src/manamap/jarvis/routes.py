"""JARVIS'S ROUTING TABLE, AS CODE (roadmap 3.2, 3.4, 8.3; 2026-12-09).

Until today the routes lived only as prose: a 13-row table in the skill headed "the eight
intents" (`docs/audit-2026-12-09.md` §1). Nothing tested it, so a route could drift
without anyone seeing; the audit lists seventeen times one did.

This module is the one home. It holds, per route:
- what Sean says, and the words that recognise it;
- what Jarvis does, kept word for word in the skill's table;
- the plan in steps, the agents it may spawn, its size tier and response target;
- what it must never do.

Three things read it:
- the skill: its intent table is RENDERED from here (`manamap pilot route --write`), and a
  test holds the two equal;
- the routing tests (`tests/test_jarvis_routes.py`): the audit's failure cases, asked
  as Sean asked them;
- the diagnostics board (Phase 4), which draws ROUTES as a graph.

`classify` is deterministic: the first route in PRIORITY with a pattern that matches.
It is a FIRST READ for Jarvis, not a gate. A question no rule recognises is a deck
question, answered from the Deck Context, and Jarvis's own reading still decides when
the words are ambiguous.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

SKILL = ROOT / ".claude" / "skills" / "jarvis" / "SKILL.md"
BEGIN = "<!-- routes:begin (rendered from src/manamap/jarvis/routes.py: manamap pilot route --write) -->"
END = "<!-- routes:end -->"

#: THE SIZE TIERS (roadmap 3.2): the most a route may take before Sean hears an answer.
TIERS = {"S": 30, "M": 180, "L": 900}


@dataclass(frozen=True)
class Route:
    key: str
    says: str                     # the table's first cell: the intent, with his words
    does: str                     # the table's second cell: what Jarvis does
    tier: str                     # S / M / L
    patterns: tuple = ()          # regexes over his words, lower-cased
    plan: tuple = ()              # the steps, in order
    agents: tuple = ()            # the sub-agents this route may spawn
    never: tuple = field(default=())   # what this route must not do (the audit's must_not)

    @property
    def target_s(self):
        return TIERS[self.tier]


ROUTES = {}
ROUTES['deck-question'] = Route(
    key='deck-question',
    says='**A question about a deck** ("how\'s Ur-Dragon on mana?")',
    does='Answer from the context. A figure the context lacks goes to the **Data Analyst**.',
    tier='S',
    patterns=(),
    plan=('context <slug> --slice <sections> (and --check)', 'queue waiting --deck <slug>', 'a figure the context lacks → data-analyst'),
    agents=('data-analyst',),
    never=(),
)
ROUTES['combo'] = Route(
    key='combo',
    says='**A combo question** ("what combos does Edgar have?", "is there an infinite in this deck?", "what\'s one card away from a combo?")',
    does='The context\'s summary block carries a **Combos** line (`--slice summary`: known lines, how many infinite and two-card, how many one card short). Answer the count from it. For the lines themselves — which cards, what they produce, the missing card — send the **Data Analyst** to `manamap pilot deck-combos <slug> --json` (< 1 s, writes nothing). "Not computed" means `deck-combos <slug> --write` has not run; offer it. A line is Spellbook\'s claim about the cards, never a proof the deck assembles it — that is The Kill and the goldfish.',
    tier='S',
    patterns=('\\bcombos?\\b', '\\binfinite\\b', 'one card (away|short)'),
    plan=('context <slug> --slice summary (the Combos line)', 'deck-combos <slug> --json via data-analyst for the lines'),
    agents=('data-analyst',),
    never=(),
)
ROUTES['pilot-log'] = Route(
    key='pilot-log',
    says='**A pilot log** ("I played Sharknado, here\'s my log")',
    does='Story 2 below.',
    tier='M',
    patterns=('\\bi played\\b', "\\bhere'?s my (log|notes)\\b", '\\bgame notes?\\b', '\\bpilot log\\b', '\\blog (a|this|the) game\\b'),
    plan=('deck-notes <slug> add (his words, verbatim)', 'debrief → captains-log', 'context-keeper MODE log'),
    agents=('debrief', 'captains-log', 'context-keeper'),
    never=(),
)
ROUTES['card-search'] = Route(
    key='card-search',
    says='**Card search** ("find me cards that do X", "cards like Y")',
    does='**When the ask is about the deck\'s ENGINE** ("more experience", "double the counters", "more of what the commander eats"), run `manamap pilot resource-scan <slug>` FIRST (~2 s, read-only): every card in the identity that makes or multiplies the declared resource, from card text, each marked READ or BLIND by the goldfish. The search is driven by the engine, never by what the goldfish can read — that is how Toph and proliferate were missed for a whole Meren session (2026-11-08). No `resources` in the brief → say so and offer to declare one. Otherwise **hunt, then judge** (2026-12-09, roadmap 1.2, 1.3): spawn `card-scout` with the slug and his words; it returns an UNRANKED pool, every query logged under one hunt name, and `manamap pilot hunt <slug> --hunt <name>` scores its breadth (BROAD, or NARROW with reasons: it widens once). Then spawn `card-judge` with the pool and the slot\'s job: each candidate against the card it would replace, better / worse / situational, each citing one of the pilot\'s rules (`docs/rules-of-thumb.md`). Check its JSON with `manamap pilot validate-judgment <slug> --file <path>` before relaying. Relay the better ones (or NO CHANGE), then **offer** to put the list on a watch list (`watchlist.add_set`, as `/incubate` does); never add it unasked. **Search by what the cards DO** (audit cases 3, 4): the engine\'s oracle phrasings ("Dragon spells cost", "whenever a Dinosaur enters") with no `--type` filter, then `similar-cards` from the best in-deck card — a type filter alone missed Sarkhan, Soul Aflame (2026-11-28) and read Gishath\'s dinosaurs by type, never by ability.',
    tier='M',
    patterns=('\\bfind me\\b', '\\bcards? like\\b', '\\banything better than\\b', '\\bmore (ways|cards|sources) (to|of|that|for)\\b', '\\bmore \\w+s for\\b', '\\bscout\\b', '\\bsearch for\\b'),
    plan=('resource-scan <slug> when the ask is about the engine',
          "card-scout hunts: card-search --oracle sweeps of the engine's phrasings and --seed the best in-deck card, every query under --log --hunt <name>",
          'hunt <slug> --hunt <name>: BROAD, or widen once',
          'card-judge: each candidate vs the card it would replace, better / worse / situational, each citing a rule of thumb',
          "validate-judgment <slug> --file <the judge's JSON>, then relay"),
    agents=('card-scout', 'card-judge'),
    never=('a type filter as the only query', 'filtering candidates by what the goldfish can read'),
)
ROUTES['swap'] = Route(
    key='swap',
    says='**A swap proposal** ("should I swap A for B?")',
    does='**Story 7: a study** (2026-11-21). Answer from the context if it settles it; otherwise open a study (`study <slug> new "…" --out A --in B [--branch B]`), read the two cards\' dossiers (`card-dossier <slug> "<card>"` — the pilot\'s words in the log, the debrief\'s reads, stacks, engine stage, recon, neighbours, coverage), then spawn **in parallel** the `strategist` (an argument), `deck-doctor` (MODE prescribe, one question) and `rules-question` (if an interaction turns on it), each handed `study <slug> show NNN --facts`; `data-analyst` for a figure the facts lack. Keep every answer with `study add`. **The goldfish only if every named card reads `seen`** and the study wants its row: `try <slug> --out A --in B` (~10 s; it prints coverage first and WITHHOLDS its rows on a BLIND card — never `--blind-ok` to get a number). `forge-cast-check` only for "will the AI cast it"; a **scenario slice** when it turns on a board no instrument sees (removal, blockers, an opponent\'s answer): spawn `scenario-sim`, show Sean the board, and on his OK run `scenario-ab`. Then the call in HIS words: `study <slug> call NNN --decision approve\\|decline\\|no-change --decided-by … --pilot-words "…"`, `install`. NO CHANGE is a valid answer; never force a swap.',
    tier='L',
    patterns=('\\bswap\\b', '\\bshould i (add|play|run|put)\\b', '\\bin for\\b', '\\breplace\\b'),
    plan=('study <slug> new "…" --out A --in B (its lane fact sizes the change: `lane <slug> --out A --in B`)', 'card-dossier <slug> "<card>" for each card', "by the lane: JUDGMENT -> card-judge (rules of thumb, no simulation); GOLDFISH-PACKAGE -> try every swap at once, KPI rows first; FORGE-DEFERRED -> judgment, net-change directional", "strategist + deck-doctor (MODE prescribe) [+ rules-question] in parallel, each given the study's facts", "the goldfish's row only if every named card reads seen", 'study template <slug> NNN -> the synthesis in call.reading; call in his words, then install'),
    agents=('card-judge', 'strategist', 'deck-doctor', 'rules-question', 'data-analyst', 'scenario-sim'),
    never=('a goldfish row as the first step or as the reason', 'the goldfish as the sole decider'),
)
ROUTES['pile'] = Route(
    key='pile',
    says='**Build a branch\'s pile** ("find cards for this hypothesis", "build a pile for clash-v1", "work the slot")',
    does='**`/build-pile`** (2026-12-14): a DEV branch\'s hypothesis broken into angles (job, phrasings, seed, incumbent, the row it should move), at most two question agents (`strategist`, `rules-question`, `data-analyst`), one `card-scout` per angle (oracle phrasings, keyword features and the ability embedding), one `card-judge`, then the better and situational cards written into the branch\'s pile with a reason each (`deck-branch <slug> pile <branch> --pile-json`). Say the agent count first; it never stages. A list from the map arrives as a CSV: `deck-branch <slug> pile <branch> --csv <file>`.',
    tier='L',
    patterns=('\\bpile\\b', '\\bhypothesis\\b', '\\bwork the slot\\b', '\\bopen slot\\b'),
    plan=('deck-branch <slug> list and pile <branch>: the hypothesis, the open slots, the pile',
          'the angles, shown to Sean', 'at most two questions', 'one card-scout per angle',
          'one card-judge, validate-judgment', 'deck-branch <slug> pile <branch> --pile-json'),
    agents=('strategist', 'rules-question', 'data-analyst', 'card-scout', 'card-judge'),
    never=('stage, override, propose or merge', 'a keep as an incumbent', 'a card past the Game Changer allowance'),
)
ROUTES['cut'] = Route(
    key='cut',
    says='**A cut question** ("what\'s the weakest card in Edgar?", "what comes out for more ramp?", "cut it?")',
    does='**Story 7: a study, like a swap** (audit cases 8, 10, 11, 12). Before any card is named, read the keep list (`protected.json`) and the standing keeps, and never present one as a cut, whatever an agent says. A card the goldfish reads DARK or invisible is a floor, never a cut. One game in the log is not evidence for a cut, and protection is for the A team: an unused night never justifies cutting it. Read the log whole (`card-dossier`), then spawn the `strategist` and `deck-doctor` (MODE prescribe) in parallel. Nothing clearly weaker → say NO CHANGE in one line.',
    tier='L',
    patterns=('\\bcut\\b', '\\bweakest\\b', '\\bcomes? out\\b', '\\btake out\\b', '\\bwhat (do i|can i|should i) (cut|drop|pull)\\b'),
    plan=('study <slug> new "…"', 'protected.json and the standing keeps read before any card is named', 'card-dossier: the log read whole', 'strategist + deck-doctor (MODE prescribe) in parallel', 'NO CHANGE in one line when nothing is clearly weaker'),
    agents=('strategist', 'deck-doctor'),
    never=('a standing keep presented as a cut', "a DARK card cut on the goldfish's word", 'a cut read off one game', 'protection cut after an unused night'),
)
ROUTES['strategy'] = Route(
    key='strategy',
    says='**Strategy research** ("how do strong Edgar lists handle wipes?")',
    does='Spawn `strategist` with the slug and his question: a ≤12-line argument citing `strategy:<id>` sections, the web only when the companion and the context leave it open. `/research-strategy` is the slow path that EXPANDS the doc — offer it for the gaps the Strategist names, never run it unasked. **A clear staple gets a plain yes** (audit case 2): when the strategist and the deck\'s plan agree, say so; caution is for marginal cards, never a reason to hold back a staple for want of a goldfish read. **A marginal question** ("what should the third Game Changer be?") gets one line and NO CHANGE when nothing is clear — never a study per candidate (case 6).',
    tier='M',
    patterns=('\\bhow do (strong|good|other)\\b', '\\bauto-?include\\b', '\\bgame changer\\b', '\\bstrategy\\b', '\\bmatchup\\b', '\\bhow (should|do) i (play|pilot|beat)\\b', '\\bstaple\\b'),
    plan=('strategist with the slug and his question', 'one plain line when the answer is clear (a staple yes, or NO CHANGE)'),
    agents=('strategist',),
    never=('a study opened for a close-to-a-tie card', 'a staple held back for want of a goldfish read'),
)
ROUTES['rules'] = Route(
    key='rules',
    says='**A rules question** ("does Nest of Scarabs trigger on persist?")',
    does='Spawn `rules-question` with the question and the cards it names: a yes/no with the rule quoted verbatim, or "Not settled". A whole multi-step line is `/resolve-stack` — ask first, it is a loop.',
    tier='M',
    patterns=('\\bdoes .+ trigger\\b', '\\bcan i respond\\b', '\\brules?\\b', '\\bon the stack\\b', '\\bdoes .+ (count|work) (as|with)\\b'),
    plan=('rules-question with the question and the cards it names', 'a multi-step line → /resolve-stack (ask first)'),
    agents=('rules-question',),
    never=(),
)
ROUTES['bracket'] = Route(
    key='bracket',
    says='**A bracket question** ("does Thassa\'s Oracle push Sharknado out of bracket 3?")',
    does="**The call is yours, never Sean's** (audit case 13): `manamap pilot bracket-check <slug>` (the floor), the card's Game Changer flag, and `deck-combos <slug> --json` for a two-card infinite (bracket 4). State the bracket and what decided it.",
    tier='S',
    patterns=('\\bbracket\\b',),
    plan=('bracket-check <slug> (the floor)', "the card's Game Changer flag", 'deck-combos <slug> --json for a two-card infinite', 'state the bracket and what decided it'),
    agents=(),
    never=('asking Sean which bracket it is',),
)
ROUTES['queue'] = Route(
    key='queue',
    says='**The R&D factory** ("what\'s in the queue? what did you find? vet the inbox, work the queue")',
    does='`manamap pilot queue list` (fleet) or `--deck <slug>`: the inbox, then the ranked queue with each priority; `queue log` is the R&D log (results, evidence, recommendations, his calls). Summarise in a sentence or two: what is in the inbox, what is promoted, what waits for his call; the page is the R&D panel on `viz/jarvis.html`. "Vet the inbox" and "work the queue N" are `/incubate` (agent spend, on his word; the cheap methods run by themselves after a vet). "Add this to the queue" or a passing "I wonder if…" is `queue capture --source sean` (free). His calls: `queue decide Q### iterate --next "…"|merge|close|watch`.',
    tier='S',
    patterns=('\\bqueue\\b', '\\bwhat did you find\\b', '\\binbox\\b', '\\bR&D\\b'),
    plan=('queue list [--deck <slug>]', 'queue log for results', 'a sentence or two: inbox, promoted, waiting for his call'),
    agents=(),
    never=(),
)
ROUTES['branch'] = Route(
    key='branch',
    says='**Review a branch** ("show me mean-v1", "what\'s on the Edgar branch", "how does the package look")',
    does='**The studies first** (2026-11-21): `study <slug> list` — the branch\'s decided questions, each call and who decided, in the pilot\'s words; a branch with none has not been decided about, say so. Then the branch\'s STORED files — `data/decks/<slug>/branches/<name>/branch.json` (the declaration: `why`, the staged swaps with the pilot\'s reasons) and, as ONE instrument\'s read, `net_change.json` (`coverage` — what it could see of the cards that moved — then the rows as a whole profile by axis, `blind_spots`) plus `cast_proofs.json` and the branch row in `info.json` (`study`, `state`, `measured`, `stacks`); **never re-run `net-change`**, which recomputes 20,000 games. Answer in a few lines: the studies and their calls, the state, what the bench knows about the cards that moved, then the goldfish\'s read labelled as such (never its word as a headline, never one row), what Forge\'s AI did with each add — and give the page: `viz/branch.html?deck=<slug>&branch=<name>` (the deck page\'s Branches rack lists them all, newest first; the workbench\'s Branches rack and each card\'s row link the live ones). A branch\'s state is OPEN, PROPOSED (accepted as the deck\'s next version, not yet merged), PROPOSED · STALE, PROPOSED · OUTRUN, MERGED or REJECTED; the bench keeps no count of who owns which card (2026-11-22), so there is no bill, no pull list and nothing a branch waits on but his word. `deck-info <slug>` prints the BRANCHES block if he is in the terminal. **And write the summary if the branch has none** (2026-10-20 — the pilot: the workbench row was "too git like… have Jarvis summarize the objective/name and quick description"): `manamap pilot deck-branch <slug> summary <name> --title "<the branch in words, ≤80 chars>" --blurb "<one sentence: what it would swap and why, ≤320 chars>"` — no digits in either (figures live in the measured fields and a quoted one goes stale on the next run); the pages read `summary` off `info.json` as the row\'s headline. Refresh it when the branch\'s intent changes (restaged, rebased). **A card the instrument reads DARK is argued, not left** (audit case 7): fix the goldfish in the session or send the strategist or the doctor to argue it, and say which.',
    tier='M',
    patterns=('\\bbranch\\b', '\\bthe package look\\b', '\\b[a-z]+-v\\d+\\b', '\\bkeep improving\\b'),
    plan=('study <slug> list', 'branch.json and the stored net_change.json, cast_proofs.json, info.json row', 'deck-branch <slug> rounds <name>: the loop\'s status and stopping rule', 'a DARK card → strategist or deck-doctor to argue it', 'the page: viz/branch.html?deck=<slug>&branch=<name>', '"keep improving it" / "work the branch" → /branch-loop (hunt, judge, lane, pitch, stage on yes, re-measure, round; never merges)'),
    agents=('strategist', 'deck-doctor', 'card-scout', 'card-judge'),
    never=('re-running net-change', 'reporting a blind spot and stopping'),
)
ROUTES['proxies'] = Route(
    key='proxies',
    says='**Print the proxies** ("print the proxies for branch X", "proxy me these cards")',
    does='`manamap pilot proxies <slug>@<branch> [--have "Card"]… --dry-run` first and read the list back — `--have` is whatever he says he already has, in his words, never a lookup — then the same command without `--dry-run` writes the PDF to the Desktop and opens it. `/print-proxies` is the long form (print at 100%, cut on the crop marks).',
    tier='S',
    patterns=('\\bproxy\\b', '\\bproxies\\b'),
    plan=('proxies <slug>@<branch> --dry-run, read back', 'then without --dry-run'),
    agents=(),
    never=(),
)
ROUTES['watch'] = Route(
    key='watch',
    says='**What he\'s watching** ("show me the candidates")',
    does='`manamap pilot watch <slug> list`; a verdict is `watch <slug> mark <SET> "<card>" <verdict>`. Marks land in `watchlist.json`.',
    tier='S',
    patterns=('\\bcandidates\\b', '\\bwatch ?list\\b', '\\bwatching\\b'),
    plan=('watch <slug> list', 'watch <slug> mark <SET> "<card>" <verdict>'),
    agents=(),
    never=(),
)
ROUTES['edit'] = Route(
    key='edit',
    says='**A deck edit** ("make the swap")',
    does='Story 6 below. Go-ahead first. **`save-version` is the whole job while he iterates** (audit case 15): never chain `regen --fleet`, `make artifacts`, a prepush or a Keeper pass onto it. **Staging reads the OUT list back first** and names any standing keep it would cut (case 9).',
    tier='S',
    patterns=('\\bmake the swap\\b', '\\bsave (that|it|this) as a version\\b', '\\bsave-version\\b', '\\bstage\\b', '\\bapply (the|that|it)\\b'),
    plan=('edit <slug> (bench) or deck-branch stage (sleeved), OUT list read back first', 'save-version <slug> --note "…"'),
    agents=(),
    never=('regen --fleet', 'make artifacts', 'make full', 'a Keeper pass mid-iteration', 'a Forge run'),
)
ROUTES['rating'] = Route(
    key='rating',
    says='**How strong is it / rank my decks** ("how strong is Gishath?", "rank my decks")',
    does='From `data/decks/<slug>/rating.json` when `manamap pilot validate-rating <slug>` says it is current: the grade (or its range, when `grade_display` says the deck\'s instruments diverge) with its group, P(1st) and the no-significance line — "C–B in Bracket 4, 1 of 3, P(1st) 72% — ★ coaching, instruments divergent, n too small for significance" — plus the top `withheld` reason. Stale or absent → say so and **offer** `/rate-deck` (a loop; never run it unasked). "Rank my decks" → `manamap pilot rating --all`, quoted as printed, skeleton rows named as skeletons. **Never offer a Forge run as the power check** (audit case 16): the floor, the goldfish\'s speed columns and the DTI, and say no instrument ranks power across the fleet yet.',
    tier='S',
    patterns=('\\bhow strong\\b', '\\brank (my|the)\\b', '\\brated?\\b', '\\brating\\b', '\\bdeckcheck\\b'),
    plan=('rating.json if validate-rating says current', 'rating --all for the fleet', 'deckcheck.json and bracket_report.json beside it'),
    agents=(),
    never=('a Forge run offered as the power check',),
)
ROUTES['go-ahead'] = Route(
    key='go-ahead',
    says='**A go-ahead** ("go ahead with the new tag", "do it", "run it")',
    does='**Say what it costs before anything heavy starts** (audit case 14): a retrain, a corpus refresh, `regen --fleet`, a prepush or a Forge run gets one line — what runs, how long, why — and waits for a yes. A go-ahead starts a heavy job in the same turn only when its cost was already stated.',
    tier='S',
    patterns=('^\\s*(ok,?\\s*)?(go ahead|do it|run it|ship it|go for it)\\b',),
    plan=('state what runs, how long and why', 'wait for a yes'),
    agents=(),
    never=('a heavy job started in the same turn as the go-ahead',),
)

#: The order rules are tried in: the most specific words first. "make the swap" is an
#: edit before it is a swap; "cut it?" after a night's play is a cut, not a pilot log.
ROUTES['refresher'] = Route(
    key='refresher',
    says='**Before a game night** ("what changed since I last played Edgar?")',
    does='`manamap pilot refresher <slug>`: the last logged game\'s list against today\'s, in copies, lands last, and the combo lines the new cards opened; the deck page\'s "Play it" leads with it. Then the game plan from the context in two sentences.',
    tier='S',
    patterns=('\\bsince i last played\\b', '\\bsince (the )?last (game|time)\\b', '\\bgame night\\b', '\\brefresh(er)? me\\b'),
    plan=('refresher <slug>', 'context <slug> --slice summary', 'two sentences: what is new, then the plan'),
    agents=(),
    never=(),
)
ROUTES['findings'] = Route(
    key='findings',
    says='**What the nightly run found** ("anything new? what came up overnight?")',
    does='`manamap pilot findings`: new sets since the corpus, unread games, queue items waiting, outclassed pairs, studies due, each with the command that acts on it. Act on none without his word: the drains spend tokens and a corpus refresh is heavy.',
    tier='S',
    patterns=('\\bfindings\\b', '\\bovernight\\b', '\\banything new\\b', '\\bnightly\\b'),
    plan=('findings', 'a sentence per kind; name the command for each and wait for his word'),
    agents=(),
    never=('run /refresh-corpus, /outclassed-drain or /incubate unasked',),
)
PRIORITY = ('go-ahead', 'refresher', 'findings', 'pilot-log', 'edit', 'proxies', 'queue', 'watch', 'rating', 'bracket', 'combo', 'pile', 'branch', 'rules', 'cut', 'card-search', 'swap', 'strategy')

#: The order the skill's table lists them in.
ORDER = ('deck-question', 'refresher', 'findings', 'combo', 'pilot-log', 'card-search', 'pile', 'swap', 'cut', 'strategy', 'rules', 'bracket', 'queue', 'branch', 'proxies', 'watch', 'edit', 'rating', 'go-ahead')

DEFAULT = "deck-question"


def _deck_words():
    """{word: slug} for the decks in the manifest: the slug, its first part, and the
    commander's first name (Edgar, Gishath, Meren), so "on edgar" finds edgar-vampires."""
    # Through config, never a path of our own: `MANAMAP_DATA_DIR` (and a test's bench)
    # moves the decks, and a route that looked in the repo found none of them there.
    from manamap import config
    path = config.DECKS_DIR / "index.json"
    try:
        decks = json.loads(path.read_text())["decks"]
    except (OSError, ValueError, KeyError):
        return {}
    words = {}
    for d in decks:
        slug = d.get("slug")
        if not slug:
            continue
        words.setdefault(slug, slug)
        words.setdefault(slug.split("-")[0], slug)
        first = (d.get("commander") or "").split(" ")[0].strip(",").lower()
        if len(first) > 3 and first != "the":
            words.setdefault(first, slug)
    return words


def deck_in(question):
    """The deck his words name, or None."""
    text = question.lower()
    for word, slug in sorted(_deck_words().items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"(?<![\w-]){re.escape(word)}(?![\w-])", text):
            return slug
    return None


def classify(question):
    """`(route, matched)`: the first route in PRIORITY whose pattern matches his words,
    with the words that matched; else the default deck question and None."""
    text = " ".join(question.lower().split())
    for key in PRIORITY:
        for pattern in ROUTES[key].patterns:
            hit = re.search(pattern, text)
            if hit:
                return ROUTES[key], hit.group(0)
    return ROUTES[DEFAULT], None


def render_table():
    """The skill's intent table, rendered from ROUTES."""
    lines = ["| Sean says | Route · target | You do |", "|---|---|---|"]
    for key in ORDER:
        r = ROUTES[key]
        lines.append(f"| {r.says} | `{r.key}` · {r.tier} < {r.target_s} s | {r.does} |")
    return "\n".join(lines)


def skill_table(text=None):
    """The table between the skill's markers, as it stands on disk."""
    text = SKILL.read_text() if text is None else text
    if BEGIN not in text or END not in text:
        return None
    return text.split(BEGIN, 1)[1].split(END, 1)[0].strip()


def write_skill():
    """Re-render the skill's table in place. True if the file changed."""
    text = SKILL.read_text()
    if BEGIN not in text or END not in text:
        raise SystemExit(f"{SKILL} has no routes markers; nothing to render into")
    head, rest = text.split(BEGIN, 1)
    tail = rest.split(END, 1)[1]
    new = f"{head}{BEGIN}\n{render_table()}\n{END}{tail}"
    if new == text:
        return False
    SKILL.write_text(new)
    return True


def explain(question):
    """The route for his words, as a dict (what `route --json` prints)."""
    route, matched = classify(question)
    return {"question": question, "route": route.key, "matched": matched,
            "deck": deck_in(question), "tier": route.tier, "target_s": route.target_s,
            "plan": list(route.plan), "agents": list(route.agents), "never": list(route.never)}


def main(args):
    if getattr(args, "write", False):
        changed = write_skill()
        print(f"{SKILL.relative_to(ROOT)}: {'table re-rendered' if changed else 'already current'}")
        return
    if getattr(args, "render", False):
        print(render_table())
        return
    if not args.question:
        raise SystemExit('give his words: manamap pilot route "should I swap A for B on edgar?"')
    e = explain(" ".join(args.question))
    if getattr(args, "as_json", False):
        print(json.dumps(e, indent=2))
        return
    why = f'matched "{e["matched"]}"' if e["matched"] else "no rule matched: a deck question by default"
    print(f"ROUTE  {e['route']}  ({e['tier']}, < {e['target_s']} s) — {why}")
    print(f"  deck: {e['deck'] or 'not named; read page-state, or ask'}")
    for i, step in enumerate(e["plan"], 1):
        print(f"  {i}. {step}")
    if e["agents"]:
        print(f"  agents: {', '.join(e['agents'])}")
    for n in e["never"]:
        print(f"  never: {n}")
