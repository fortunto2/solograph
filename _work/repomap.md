# Repo map (0.24.0) — work log

Owner: solo (Rustam, 2026-12-18). A loop with a metric.

- **Metric:** tool calls and tokens per "where is X" question at equal recall, on the eval owner's 20
  questions (their arm, headless `claude -p`). Their baseline for a query-ranked map built outside
  solograph: -1.9 tool calls (-40%), -25% tokens against grep alone, recall equal.
- **Evaluator (theirs, fixed):** the eval arm rerun with
  `symbol_search {query, mode: "map", project}`. Asked 18 Dec 2026.
- **First rerun (eval owner, 18 Dec 2026, one run, commit c0ec6ac):** recall 1.00, tool calls
  halved, output about 10% heavier than their prototype map. Default budget 3000 -> 2700 to close
  that gap; second rerun pending.
- **Local checks (ours):** `scripts/repomap-check.py BIN DB` (rank of the known answer file, 16
  questions on this repository) and the timings below.

## Decisions
- Reference count = code files of the same project that mention the name, less the files that define
  it. Kept per definition (`symbols.refs`).
- Mentions come from `files.idents`: sorted 32-bit FNV-1a hashes of each code file's identifiers
  (3+ characters, files up to 1 MB). After a scan that changed anything, the project's counts are
  recounted from the stored hashes: unchanged files are not read again. A table of names would be
  several times larger; hashes of only the known names would miss a definition added later.
- Markup and config (yaml, html, css, toml) give no identifiers: a third of the files, references
  nobody ranks by.
- Signature = the source line the name is on, trimmed, 120 characters at most; stored for depth 0
  and 1 only.
- Depth = how many other captured definitions enclose it. A Rust method is depth 0 (an impl block is
  not a definition); a Python or TypeScript method is depth 1 and is printed only when the query
  names it.
- Rank = (2 x path match + name match + best single name) x (0.5 + share of the query covered)
  x (1 + 0.15 x ln(1 + references)); terms weigh by rarity across the files; question words dropped.
  Files with no match follow, by references, under a divider line.
- One file takes at most budget/12 tokens; inside it the definitions the query names stay first,
  then the most referred-to.
- The MCP answer is plain text, not JSON: a JSON string would spend a token on every line break.
- No project given: the map runs over every project (285 ms), each path prefixed with its project.
- Not built, by the eval: a model-written summary index, embeddings.

## Ledger (18 Dec 2026, this Mac, 195 projects / 30.7k files / 195k definitions)

| | 0.23.13 | 0.24.0 |
|---|---|---|
| scan from scratch | 40.4 s | 34.0 s |
| scan, nothing changed | 8.2 s | 4.5 s |
| portfolio.db | 29.8 MB | 66.6 MB |
| `symbols "scan project" -p solograph` | 13 ms | 18 ms |
| `explain life2film` | 13 ms | 8 ms |
| map, one project (83 and 1.7k files) | | 9-11 ms |
| map, every project | | 285 ms (280 ms CPU after 0.24.2, was 340) |

One run each for the scans, median of 7 for the queries; the second scan in each pair ran on a warm
file cache, so read the scan times as "not slower", not as a speed-up.

| attempt | in map (3000 tokens) | top 3 | MRR | kept |
|---|---|---|---|---|
| path weight 1, file cap budget/12 | 16/16 | 12/16 | 0.730 | baseline |
| path weight 2 | 16/16 | 13/16 | 0.783 | kept |
| path weight 3 | 16/16 | 15/16 | 0.835 | reverted: one repository, module-level questions |

## Simplify pass (18 Dec 2026, in c0ec6ac)
Four review agents (reuse, simplification, efficiency, altitude). Applied: term masks folded once,
one LEFT JOIN instead of two queries, `listed()` returns pairs, a name hashed once in
`count_references`, no per-column check in `migrate`, a bounded window in `signature()`.
-6 net lines; 8 of 8 maps byte-identical to 0.24.0 on the live store. Not applied: skipping names
nested two deep (it changed the ranking), a shared stop-word list with kb/hint.rs (different jobs),
a `mode` enum (an empty string must still mean "search").

## Second simplify pass (18 Dec 2026, 0.24.2)
Applied: definitions ordered by line in Rust instead of SQL (the three-key ORDER BY built a
temporary B-tree: all-projects map 340 -> 280 ms CPU); `Portfolio::resolve` and `not_found` shared by
the map and `explain`; budget and ranking numbers named (`HEADER_ROOM`, `FILE_SHARE`,
`COVERAGE_FLOOR`, `DIVIDER`); the default budget written in the constant and the schema comment only;
`block` formats each line once; `ident_hashes` and `extract_source` shorter; the MCP contract test no
longer pins the header wording. Checked against 0.24.1: 10 of 10 maps byte-identical, and two fresh
scans (old and new binary, 195,299 definitions) give the same rows and identifier hashes.
Not applied: a cache of split names (118k distinct of 195k, the map would eat the gain); making
`project_info` in server.rs call `resolve` (it needs the registry entry, a different lookup).

## Open
- The eval owner's second rerun at 2700 tokens: tool calls, tokens, recall.
- About 15 files fit in 3000 tokens; test functions with long names take room in files that match.
