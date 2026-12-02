# docs/: the documentation

Loaded when a session opens a file here; the root [`AGENTS.md`](../AGENTS.md) still governs.

- [`README.md`](README.md) routes everything under `docs/`; each folder's index is its own `README.md`.
- A page is a cache of the code. Where it disagrees with a `.py` file, check the code (`path::Symbol`, `path:line`) and fix the page. `bench/check_doc_links.py` fails on a link, `path:line` or `path::Symbol` that no longer resolves.
- `research/` holds dated studies: what was seen on a date, not current rules. `archive/` is frozen. `projects/` has its own guide.
