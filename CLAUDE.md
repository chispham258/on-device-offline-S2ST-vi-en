# OneVoice — Project Conventions

Speech-to-speech translation benchmark framework. Vietnamese ↔ English /
Mandarin / Korean, fully offline. Target edge devices: Raspberry Pi 5 with AI
HAT+ 2 (Hailo-10H) and NVIDIA Jetson Orin (D89, D92).

## Read first

- Spec of record: `docs/superpowers/specs/2026-08-01-onevoice-benchmark-framework-design.md`
- Current state, decision ledger (one line per D), open questions: `docs/KNOWLEDGE.md`
- Map of every doc and its status: `docs/INDEX.md`; full pre-condensation
  ledger text: `docs/archive/KNOWLEDGE-full-2026-11-22.md`

`deep-research-report.md`, `GPT_suggestion.md`, `GEMINI_REVIEW.md`, and
`DEEPSEEK_REVIEW.md` are inputs, not ground truth. All four assert that work is
done against a repository that was empty. Every number they contain lives in the
Assumed claims table until we measure it.

## Working rules

- **Phase gates.** Work proceeds one phase at a time. A phase is not finished
  until its gate in `docs/KNOWLEDGE.md` is green. Do not start the next phase
  early. Invoke the `phase-gate` skill to check.
- **TDD.** Write the failing test, run it and watch it fail, implement, watch it
  pass, commit. A test that never failed proves nothing.
- **Update the ledger at every gate.** `docs/KNOWLEDGE.md` is the mechanism that
  keeps project knowledge current; a stale ledger is worse than none.
- **Assumed vs verified.** Never promote a number to Verified without a linked
  measurement taken on hardware we control.

## Commands

```bash
uv sync --extra dev       # install
uv run ruff check .       # lint
uv run pytest             # test
uv run python scripts/phase_gate.py 0   # check a phase gate
```

## Code conventions

- Abstract base classes are named `Base*` (`BaseASR`, `BaseMT`). Test doubles
  live in `src/onevoice/components/dummy/`.
- Components are streaming-shaped: `push()` / `flush()` / `reset()`. Batch
  models wrap by buffering until `flush()`. This is D6 — do not add a batch
  interface alongside it.
- The evaluator must not import the pipeline or any model code. This is D5 and
  it is what lets metrics be recomputed without re-running models.
- Type-annotate public functions.

## Commit messages

Conventional Commits (`feat:`, `fix:`, `docs:`, `ci:`, `test:`, `refactor:`).
Explain *why* in the body when the reason is not obvious from the diff.

Do **not** add a `Co-Authored-By: Claude` trailer.
