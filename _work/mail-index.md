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

## Open
- [ ] Rustam: `solograph mail login --account rs|sd|l2f` (browser).
- [ ] First sync; measure real msg/s and DB size; decide `query = "newer_than:Ny"` for l2f if the DB is too big.
- [ ] Cron/launchd `solograph mail sync` next to the nightly refresh.
