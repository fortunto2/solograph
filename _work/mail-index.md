# Mail index (0.22.0) — work log

## Decisions
- One index for all boxes: ~/.solo/mail/mail.db, `account` column. Body lives only in FTS (redacted, ё-folded), not twice.
- OAuth: gws's own installed-app client (client_secret.json read in place), scope gmail.readonly only; login refuses a grant with any other scope and an address that differs from accounts.toml `email`.
- Keychain via /usr/bin/security; the token is written through `security -i` stdin, never argv. No keyring crate.
- HTTP: ureq 3 + rustls + bundled webpki roots (sidesteps the trustd "0 roots" issue the gws wrappers work around).
- Full import = profile historyId first, list ids, queue table, 8 worker threads. Resumable; `-n` caps fetches per run.
- Incremental = history.list; cursor moves only when the queue is empty. 404 = expired → resync (list, drop gone, fetch new, minimal-get labels of the rest).
- Spam/Trash excluded, like messages.list; leaving trash = re-fetch.
- Quoted reply lines (`> `) not indexed; body capped at 64 KB.
- mail_search: only when the index exists and only on stdio. mcp-http never serves mail, even with SOLOGRAPH_MCP_WRITE=1 (found the hole while wiring it).
- Accounts file ~/.solo/mail/accounts.toml (personal addresses stay out of the public repo). Written on this Mac: rs, sd, l2f.

## Sizes (getProfile, 4 Dec 2026)
- rs rust.starman: 24,957 · sd info@superduperai: 8,060 · l2f info@life2film: 400,418
- Gmail quota ~250 units/s/user, get=5 → ≤50 msg/s: rs ~10 min, sd ~3 min, l2f ~2.5 h (resumable).

## Token from gws (4 Dec 2026, Rustam: "токен вытащить уже из того что есть")
- `mail login --account all --from-gws`: `gws auth export --unmasked` piped straight in (never printed), client_id must match client_secret.json, email must match accounts.toml, refresh token → Keychain.
- gws grants are wide (drive, calendar, gmail.modify) and hold no gmail.readonly; Google narrows on refresh only to scopes granted verbatim, so readonly → invalid_scope.
- Decision: each access token is narrowed at refresh to gmail.readonly, else gmail.modify alone; any wider grant in the answer is refused. Departs from "readonly only" at the token level; the code still only GETs. A browser `mail login` restores a true readonly token any time.
- Measured sd: 8,060 msgs in 447 s (18 msg/s, 8 workers), DB 83 MB, search 23 ms. rs and l2f started with --workers 24.

## Open
- [x] Tokens: imported from gws for rs, sd, l2f.
- [ ] First sync; measure real msg/s and DB size; decide `query = "newer_than:Ny"` for l2f if the DB is too big.
- [ ] Cron/launchd `solograph mail sync` next to the nightly refresh.
