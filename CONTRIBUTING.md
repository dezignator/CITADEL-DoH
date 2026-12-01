
---

## File 47: `CONTRIBUTING.md`

**GitHub path:** `CITADEL-DoH/CONTRIBUTING.md`

```markdown
# Contributing to CITADEL-DoH

Thanks for considering a contribution. This is an academic reference
implementation, so the bar for correctness is high — but that means the
process is well-defined.

---

## Code of conduct

Be specific, be kind, and assume good faith. Disagreements about
approach are welcome; disagreements about facts should cite lines,
equations, or test outputs.

---

## How to propose a change

1. **Open an issue first** for anything more than a typo fix. Describe:
   - What problem you're solving
   - Which file(s) you plan to change
   - Which test(s) you expect to add or modify
2. **Wait for a maintainer's go-ahead.** This avoids duplicated effort.
3. **Fork and branch.** Branch names should be `feat/<slug>`,
   `fix/<slug>`, or `docs/<slug>`.
4. **Implement with tests.** Every code change needs a test that
   fails on the previous commit and passes on yours.
5. **Open a PR** against `develop` (not `main`). Reference the issue.

---

## Development setup

```bash
git clone https://github.com/<your-org>/CITADEL-DoH.git
cd CITADEL-DoH
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install             # optional but recommended
