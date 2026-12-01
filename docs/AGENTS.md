# `docs/`: LLM-Wiki-First Documentation

Loaded when a session opens a file here; root [`../AGENTS.md`](../AGENTS.md) still governs.

- **[`README.md`](README.md) is the master router** for the LLM wiki (`docs/`), which is the single documentation surface of the repository (`core/`, `image/`, `attention/`, `prompting/`, `steering/`, `system_prompts/`, `masked_v2v/`, `upstream/`, `ops/`, `projects/`, `research/`, `archive/`). Every folder index uses `README.md` (no separate `index.md` / `INDEX.md` files).
- **Open & active research lives on root [`../README.md`](../README.md)**; full visual capability proofs live in [`what_works.md`](what_works.md).
- **Prose is a cache of the code.** Where prose disagrees with `.py` modules on disk, verify against the code (`file:line` / symbol / constant) and fix the page.
- **[`projects/`](projects/README.md)** holds structured multi-format project atlases (`README.md`, `ledger.json`, `report.html`) built for both human reading and machine/agent querying.
- **[`research/`](research/README.md)** holds dated studies, campaign logs, and postmortems (what was observed on a date, not current rules).
- **[`archive/`](archive/README.md)** holds frozen/superseded notes left unmodified for provenance.
- **[`ops/checks.md`](ops/checks.md)** defines the check standard and inventory; root [`../AGENTS.md`](../AGENTS.md) governs collaboration style (plain American English, repo-relative paths and `$H3_*` env vars only; never literal host/mount paths or personal names).
