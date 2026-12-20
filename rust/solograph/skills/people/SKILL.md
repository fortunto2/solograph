---
name: people
description: "Find a person in the user's people graph (contacts from social networks, messengers, mail and event guest lists) and learn how to write to them: language, tone, time zone, how the user knows them. Use for who is X, who do I know at company Y or in city Z, who did I meet at event E, and before drafting a message to someone."
---

# People: who someone is and how to reach them

`people_search` reads the user's people graph, read-only. Every query word must appear
(case-insensitive, stemmed) in the person's name, other names, one-line `about`, place,
companies, or where the user knows them from (event names, "met", "intro", client).

## Finding someone

- By name, company, city, role, or the event the user met them at. Short queries: two or
  three words that would literally appear in the record.
- Results come hot first (two-way contact in the last 90 days), then warm, then cold.
  `warmth: "warm"` keeps hot and warm; `source` keeps one source.
- Prefer a warm path to a cold one: when the target is cold, look for a warm person at the
  same company or place, and check `mail_graph` with `path_to` for an introduction chain.

## Before writing to someone

Read the hit's `comms` and `tz` first. `comms` is measured from their past chats: the
language, the form of address, tone and usual length. `tz` decides when a message lands
well. Write the draft to match them, in their language, and say which channel the hit
names as usual.

`from` says where the user knows them from; `identities` lists their handles by kind
(linkedin, email, telegram, phone). For the history behind a contact, `mail_graph` on
their address gives the first message they appear in, usually the introduction.

## Care

This is data about other people. Use it for the user's task only; do not paste it into
external services or public places, and do not send anything to anyone without the user's
go.
