---
name: brain
description: "Work with the user's shared memory (the brain): read its map once per session, then leave decisions, findings and handoffs that later sessions and other agents will find. Use before work on the user's projects, notes, decisions, tasks or clients, and whenever a decision, finding or handoff should outlive this conversation."
---

# Brain: read the map, write back

The brain is the user's knowledge base when it is set up as shared memory for every
agent that works for them. Two tools touch it: `brain_start` reads, `capture` writes.

## Start: `brain_start`, once per session

Call it before work that touches the user's projects, notes, decisions, tasks or
clients. It returns the map: what lives where, which tool or file answers what, how to
write back, and today's state. It is short; one call is enough for the session. Follow
the map instead of guessing paths: if it says a kind of fact lives in a file or behind a
tool, read it there.

## Write back: `capture`

A capture is one new note in the brain's inbox, signed with the client that wrote it.
It is append-only: it never edits an existing file, and `kb_search` finds it at once.

Capture when something should outlive this conversation:

| kind | when |
|---|---|
| `decision` | a choice was made: what, who decided, when, and why |
| `finding` | something was measured or learned that changes what to do |
| `handoff` | another session or agent has to pick the work up |
| `idea` | worth keeping, not acted on now |
| `note` | anything else |

How to write one:

- One subject per note. Two decisions are two captures.
- The title is the words someone would search for it by, not a sentence about it.
- Lead with the decision or the finding, then the reason, then the numbers. A date is
  absolute (2026-12-21), never "yesterday".
- `topic` ties the note to a registry topic (`id` or `id#n`) when the work has one;
  `tags` are optional.
- To correct an earlier note, capture a new one that says what it replaces. Do not hunt
  for the old file to edit.

Do not capture what the code or git history already records, what only matters to the
current conversation, credentials, or private details of other people.
