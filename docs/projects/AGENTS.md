# docs/projects/: project dossiers

Loaded when a session opens a file here; the root [`AGENTS.md`](../../AGENTS.md) and [`docs/AGENTS.md`](../AGENTS.md) still govern.

A project dossier is a folder `<YYYY-MM-DD>_<slug>/` holding:

1. **`README.md`**: the entry page, with a summary, query recipes over `ledger.json`, and links to the docs it draws on.
2. **`ledger.json`**: the structured facts. A session that wants a fact reads it here, not from the prose.
3. **`report.html`** (optional): an offline viewer built from `ledger.json`, with no external scripts or stylesheets.

Every file, line, symbol and commit a dossier cites must resolve on disk (`bench/check_doc_links.py`).
