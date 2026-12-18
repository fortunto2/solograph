"""Rank of the known answer file in the repo map, per question.

Usage: repomap-check.py BIN DB [BUDGET]
The store must hold the project `solograph`. Glue only: every map is built by BIN.
"""

import os
import subprocess
import sys

QUESTIONS = [
    ("where is the english stemmer", "english.rs"),
    ("how are symbols extracted with tree-sitter", "scanner.rs"),
    ("where is the usage log written", "usage.rs"),
    ("split camelCase identifier into words", "text.rs"),
    ("where does the MCP server define its tools", "server.rs"),
    ("search over claude session transcripts", "sessions.rs"),
    ("which files are skipped during a scan", "scanner.rs"),
    ("bearer token check for the http mcp server", "mcp_http.rs"),
    ("packages shared between projects", "portfolio.rs"),
    ("prompt hook that hints kb pages", "kb/hint.rs"),
    ("refresh the registry of projects", "registry.rs"),
    ("redact secrets from text", "secrets.rs"),
    ("where is the project map for the session start hook built", "hook.rs"),
    ("parse package manifests for dependencies", "deps.rs"),
    ("how does kb search expand wikilinks graph", "kb/graph"),
    ("spelling correction of a query typo", "fts/spell.rs"),
]


def main() -> None:
    binary, db = sys.argv[1], sys.argv[2]
    budget = sys.argv[3] if len(sys.argv) > 3 else "3000"
    env = dict(os.environ, SOLOGRAPH_PORTFOLIO_DB=db, SOLOGRAPH_LOG="off")
    found = top3 = 0
    reciprocal = 0.0
    for question, want in QUESTIONS:
        cmd = [binary, "symbols", "--map", question, "-p", "solograph", "--budget", budget]
        out = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True).stdout
        files = [line for line in out.splitlines() if line and line[0] not in "# "]
        rank = next((i + 1 for i, f in enumerate(files) if want in f), None)
        if rank:
            found += 1
            top3 += rank <= 3
            reciprocal += 1 / rank
        print(f"{rank!s:>4} of {len(files):>2} files  {len(out) * 2 // 7:>5} tok  {question}  -> {want}")
    n = len(QUESTIONS)
    print(f"in map {found}/{n}  top3 {top3}/{n}  MRR {reciprocal / n:.3f}")


if __name__ == "__main__":
    main()
