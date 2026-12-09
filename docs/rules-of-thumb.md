# Rules of thumb: what the card judge cites (2026-12-09, roadmap 1.3)

`card-judge` compares one candidate against the card it would replace, for one slot's
job, and returns **better**, **worse** or **situational**. Every verdict cites one rule
below by its id (`rot:<name>`), and `manamap pilot validate-judgment` refuses an id that
is not here.

**Every rule is the pilot's own.** Each one was stated by Sean and is dated. A rule
gets added when he states a new one, never because an agent thought it sounded right.
A strategy claim belongs in the strategy companion (`strategy:<id>`), not here.

### rot:clear-upgrades-only — only a clear upgrade is better
A candidate is **better** only when the advantage is clear and obvious for this slot's
job. "Modest" or "close to a tie" is **worse**: the swap costs a version, a re-read and
the pilot's familiarity, for nothing he would notice at the table. (2026-11-22)

### rot:no-filler-slots — a slot is filled for a job, never for its own sake
Fitting the curve, being castable, or reading like the cards around it does not earn a
slot. If the candidate does not do the slot's job better, the verdict is worse, even when
the slot is open. (2026-11)

### rot:flat-anthems-too-slow — a flat anthem is too slow
A flat +1/+1 to everything does not earn a slot by itself. It must also draw, protect
or end the game. (2026-10)

### rot:keeps-are-kept — the keep list is never the incumbent that loses
A card in `protected.json`, or a standing keep the pilot has named (Vish Kal, Congregation
at Dawn, Brightstone Ritual, …), is never judged worse than a candidate. Judge the
candidate against another slot instead, or say so. (2026-10 → 2026-11-29)

### rot:dark-is-a-floor — what the goldfish cannot read is not weak
A card the goldfish reports DARK or invisible has no read, not a low one. Its value is
argued from its text and the log, never from the missing figure. (2026-10-19)

### rot:one-game-is-not-evidence — one game moves nothing
A card that was dead, or never needed, in one game is not worse for it. A pattern
across the log can be evidence; a night cannot. (2026-12-03)

### rot:protection-is-for-the-a-team — protection is judged against the strong table
Protection, wipe insurance and answers are judged against the A table, the strongest
one he plays. An unused night at a softer table never makes them worse. (2026-11-13)

### rot:staples-are-a-plain-yes — a clear staple is better, plainly
When the deck's plan and the format agree that a card is a clear include for this job,
say better without hedging. Caution is for marginal cards. (2026-12-01)

### rot:bracket-holds — a candidate may not move the deck out of its bracket
A Game Changer past the bracket's allowance, a two-card infinite in bracket 3, or mass
land denial in bracket 3 makes a candidate worse for this deck, however strong it is.
Bracket calls are the bench's to make, not his. (2026-11-04; 2026-10)

### rot:lands-stay-35-36 — never below 35 lands
A candidate that would take a land slot below 35 is worse. State the counted land total
on any land swap. (2026-11-13)

### rot:engine-first — the deck's engine decides the job
The slot's job is what the deck's engine needs (its declared resources, the commander's
plan), not what the card is called or what tribe it is. A candidate that feeds the engine
better is better, even if it is off-type. (2026-11-08; 2026-11-28)

### rot:cheaper-same-job — the same job for less mana is better
When two cards do the slot's job equally, the one that costs less, or asks less of the
board, is better. Equal means the same effect for this deck, not text that reads alike.
