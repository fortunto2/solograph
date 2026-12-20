# CLAUDE.md: solograph

The map for an agent working here. What the tool is and why: `README.md`.

| Where | What |
|---|---|
| `rust/solograph/src/` | the one binary: MCP server on stdio, every read as a CLI command, `http`, the nightly `scan` |
| `rust/solograph/skills/` | the server's own skills (`SKILL.md` per family), compiled in by `rust/solograph/src/skills.rs`, served over MCP |
| `rust/solograph/tests/` | the MCP contract over stdio, scan, hooks |
| `src/codegraph_mcp/` | Python only for the scrapers that fill the sources index (YouTube, ProductHunt, TrustMRR) |
| `tests/` | pytest over the scrapers; the Rust binary reads what they write |
| `scripts/` | nightly refresh, YouTube spool, ProductHunt pipeline, repo-map eval |
| `docs/` | the ProductHunt pipeline |

Commands: `make help`. Before a commit: `make check` (Python) and `make rust-check` (fmt + clippy).
Every file has a named place in `scripts/entropy.toml`; `python3 scripts/entropy.py --check` runs in
pre-commit and in the Stop gate (`.solo-verify`).
