---
name: recall
description: "Find what was done or decided before in the user's own past work: past agent sessions, notes and wiki, code across their repositories, indexed talks and posts. Use when a request leans on something earlier (as we did, what did we decide, that script, a name or id from before) and before answering from scratch."
---

# Recall: search the user's past work

Pick the index by what the answer would be written in:

| The answer lives in | Tool |
|---|---|
| a past conversation: a decision, a command, a path, an id, an error | `session_search` |
| a note or wiki page | `kb_search` |
| a function, class or file in one of the user's repositories | `symbol_search` |
| a repository you have not read yet | `symbol_search` with `mode: "map"` and `project` |
| a project's stack, status, who uses a package | `project_info` |
| a talk, channel post or launch the user indexed | `source_search` |

## Matching is by words, not by meaning

Every index is BM25 over Russian and English stems. A query finds text that contains
its words, so:

1. Write the words the text itself would contain: the command, the file name, the error
   string, the product name, the id. Not a paraphrase of the idea.
2. Nothing back: try the other language (the user may have said it in Russian and the
   code says it in English, or the reverse), then a synonym, then fewer words. Results
   that hold every word rank first; any word is the fallback.
3. A typo is respelt for you, and in `kb_search` a Russian word also searches the
   English terms of the KB's alias table. Do not spend a retry on spelling.
4. `score` compares hits within one answer only; never compare it across queries.
5. Say "nothing found" only after three formulations, and name them.

## Going deeper

- `session_search` returns sessions with matching passages. To read one further, call it
  again with that hit's `session_id` and a query: you get that session's passages that
  match. The session you are in is left out. Sessions whose transcript was deleted are
  still searchable, marked `transcript: deleted`. `project` narrows to one project.
- `kb_search` with `expand_graph: true` adds pages linked to or from the top hits;
  `path` keeps one folder; `doc_type` filters by frontmatter `type`.
- `symbol_search` finds definitions by their words ("montage profile" finds
  `resolve_montage_profile` and `MontageProfile`). For callers and usages inside one
  repository, Grep answers more. The map mode stands in for the first round of listing
  and Grep: read the lines it points at next.

## Before you act on what you found

A recalled fact is what was true when it was written. A file, flag or function it names
may have moved since: check the current code before you recommend it, and say which
date the recalled decision carries.
