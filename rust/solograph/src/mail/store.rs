//! The mail index: one SQLite file for every account. `messages` holds the
//! headers, `addrs` one row per address a message carries (the contact graph),
//! `fts` the searchable text — the body lives only there, redacted and folded like
//! every other solograph index, so it is not stored twice.

use std::path::Path;

use anyhow::Result;
use rusqlite::{Connection, OptionalExtension, params, params_from_iter, types::Value as Sql};
use serde_json::{Value, json};

use super::parse::{Addr, Message};
use crate::secrets::redact;
use crate::text::fold;

/// Bump when the layout changes: an older file is dropped and synced again.
const VERSION: i64 = 1;

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS messages(
    rowid INTEGER PRIMARY KEY,
    account TEXT NOT NULL,
    id TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    history_id INTEGER,
    date_ms INTEGER,
    from_addr TEXT,
    to_addr TEXT,
    cc_addr TEXT,
    subject TEXT,
    snippet TEXT,
    labels TEXT,
    attachments TEXT,
    UNIQUE(account, id)
);
CREATE INDEX IF NOT EXISTS messages_thread ON messages(account, thread_id);
CREATE INDEX IF NOT EXISTS messages_date ON messages(date_ms);
CREATE TABLE IF NOT EXISTS addrs(
    msg INTEGER NOT NULL,
    role TEXT NOT NULL,
    email TEXT NOT NULL,
    name TEXT
);
CREATE INDEX IF NOT EXISTS addrs_msg ON addrs(msg);
CREATE INDEX IF NOT EXISTS addrs_email ON addrs(email);
CREATE TABLE IF NOT EXISTS accounts(
    account TEXT PRIMARY KEY,
    email TEXT,
    history_id INTEGER,
    full_hid INTEGER,
    full_done INTEGER NOT NULL DEFAULT 0,
    synced_at INTEGER
);
CREATE TABLE IF NOT EXISTS pending(
    account TEXT NOT NULL,
    id TEXT NOT NULL,
    labels_only INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(account, id)
);
CREATE TABLE IF NOT EXISTS labels(
    account TEXT NOT NULL,
    id TEXT NOT NULL,
    name TEXT NOT NULL,
    PRIMARY KEY(account, id)
);
CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(subject, people, body,
    tokenize='unicode61 remove_diacritics 2');
";

/// Subject, then names and addresses, then the body.
const BM25: &str = "bm25(fts, 4.0, 2.0, 1.0)";

pub struct Store {
    pub db: Connection,
}

/// Where an account's sync stands.
#[derive(Debug, Default, Clone)]
pub struct State {
    pub email: String,
    /// The cursor for history.list; None before the first full import ends.
    pub history_id: Option<u64>,
    /// The history id taken before a full import began listing.
    pub full_hid: Option<u64>,
    pub full_done: bool,
}

impl Store {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let db = Connection::open(path)?;
        db.busy_timeout(std::time::Duration::from_secs(30))?;
        db.pragma_update(None, "journal_mode", "WAL")?;
        let have: i64 = db.query_row("PRAGMA user_version", [], |r| r.get(0))?;
        if have != VERSION {
            db.execute_batch(
                "DROP TABLE IF EXISTS messages; DROP TABLE IF EXISTS addrs; \
                 DROP TABLE IF EXISTS accounts; DROP TABLE IF EXISTS pending; \
                 DROP TABLE IF EXISTS labels; DROP TABLE IF EXISTS fts;",
            )?;
            db.pragma_update(None, "user_version", VERSION)?;
        }
        db.execute_batch(SCHEMA)?;
        Ok(Self { db })
    }

    pub fn state(&self, account: &str) -> Result<State> {
        Ok(self
            .db
            .query_row(
                "SELECT email, history_id, full_hid, full_done FROM accounts WHERE account = ?",
                [account],
                |r| {
                    Ok(State {
                        email: r.get::<_, Option<String>>(0)?.unwrap_or_default(),
                        history_id: r.get::<_, Option<i64>>(1)?.map(|h| h as u64),
                        full_hid: r.get::<_, Option<i64>>(2)?.map(|h| h as u64),
                        full_done: r.get::<_, i64>(3)? != 0,
                    })
                },
            )
            .optional()?
            .unwrap_or_default())
    }

    pub fn set_state(&self, account: &str, s: &State) -> Result<()> {
        self.db.execute(
            "INSERT INTO accounts(account, email, history_id, full_hid, full_done, synced_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6) ON CONFLICT(account) DO UPDATE SET \
             email = ?2, history_id = ?3, full_hid = ?4, full_done = ?5, synced_at = ?6",
            params![
                account,
                s.email,
                s.history_id.map(|h| h as i64),
                s.full_hid.map(|h| h as i64),
                s.full_done as i64,
                chrono::Utc::now().timestamp()
            ],
        )?;
        Ok(())
    }

    pub fn pending_count(&self, account: &str) -> Result<i64> {
        Ok(self.db.query_row(
            "SELECT count(*) FROM pending WHERE account = ?",
            [account],
            |r| r.get(0),
        )?)
    }

    /// Up to `n` queued ids: (id, labels_only).
    pub fn pending_batch(&self, account: &str, n: usize) -> Result<Vec<(String, bool)>> {
        let mut st = self
            .db
            .prepare("SELECT id, labels_only FROM pending WHERE account = ? LIMIT ?")?;
        let out = st
            .query_map(params![account, n as i64], |r| {
                Ok((r.get(0)?, r.get::<_, i64>(1)? != 0))
            })?
            .collect::<rusqlite::Result<_>>()?;
        Ok(out)
    }

    pub fn put_labels(&self, account: &str, labels: &[(String, String)]) -> Result<()> {
        for (id, name) in labels {
            self.db.execute(
                "INSERT OR REPLACE INTO labels(account, id, name) VALUES (?, ?, ?)",
                params![account, id, name],
            )?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn count(&self) -> Result<i64> {
        Ok(self
            .db
            .query_row("SELECT count(*) FROM messages", [], |r| r.get(0))?)
    }
}

pub fn queue(db: &Connection, account: &str, id: &str, labels_only: bool) -> Result<()> {
    db.execute(
        "INSERT OR REPLACE INTO pending(account, id, labels_only) VALUES (?, ?, ?)",
        params![account, id, labels_only as i64],
    )?;
    Ok(())
}

pub fn unqueue(db: &Connection, account: &str, id: &str) -> Result<()> {
    db.execute(
        "DELETE FROM pending WHERE account = ? AND id = ?",
        params![account, id],
    )?;
    Ok(())
}

fn joined(addrs: &[Addr]) -> String {
    let parts: Vec<String> = addrs
        .iter()
        .map(|a| {
            if a.name.is_empty() {
                a.email.clone()
            } else {
                format!("{} <{}>", a.name, a.email)
            }
        })
        .collect();
    parts.join(", ")
}

/// " INBOX UNREAD " — padded, so `LIKE '% X %'` matches one whole label.
fn label_field(labels: &[String]) -> String {
    format!(" {} ", labels.join(" "))
}

/// Insert or replace one message, its addresses and its text.
pub fn upsert(db: &Connection, account: &str, m: &Message) -> Result<()> {
    delete(db, account, &m.id)?;
    db.execute(
        "INSERT INTO messages(account, id, thread_id, history_id, date_ms, from_addr, to_addr, \
         cc_addr, subject, snippet, labels, attachments) \
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        params![
            account,
            m.id,
            m.thread_id,
            m.history_id as i64,
            m.date_ms,
            joined(&m.from),
            joined(&m.to),
            joined(&m.cc),
            redact(&m.subject),
            redact(&m.snippet),
            label_field(&m.labels),
            m.attachments.join(", "),
        ],
    )?;
    let rowid = db.last_insert_rowid();
    let roles = [("from", &m.from), ("to", &m.to), ("cc", &m.cc)];
    for (role, list) in roles {
        for a in list.iter() {
            db.execute(
                "INSERT INTO addrs(msg, role, email, name) VALUES (?, ?, ?, ?)",
                params![rowid, role, a.email, a.name],
            )?;
        }
    }
    let people: Vec<String> = m
        .from
        .iter()
        .chain(&m.to)
        .chain(&m.cc)
        .map(|a| format!("{} {}", a.name, a.email))
        .collect();
    let text = format!("{}\n{}", m.body, m.attachments.join("\n"));
    db.execute(
        "INSERT INTO fts(rowid, subject, people, body) VALUES (?, ?, ?, ?)",
        params![
            rowid,
            fold(&redact(&m.subject)),
            fold(&people.join(" ")),
            fold(&redact(&text)),
        ],
    )?;
    Ok(())
}

/// Remove a message; true if it was there.
pub fn delete(db: &Connection, account: &str, id: &str) -> Result<bool> {
    let row: Option<i64> = db
        .query_row(
            "SELECT rowid FROM messages WHERE account = ? AND id = ?",
            params![account, id],
            |r| r.get(0),
        )
        .optional()?;
    let Some(rowid) = row else {
        return Ok(false);
    };
    db.execute("DELETE FROM fts WHERE rowid = ?", [rowid])?;
    db.execute("DELETE FROM addrs WHERE msg = ?", [rowid])?;
    db.execute("DELETE FROM messages WHERE rowid = ?", [rowid])?;
    Ok(true)
}

/// Replace a message's labels; false when the index does not hold it.
pub fn set_labels(db: &Connection, account: &str, id: &str, labels: &[String]) -> Result<bool> {
    let n = db.execute(
        "UPDATE messages SET labels = ? WHERE account = ? AND id = ?",
        params![label_field(labels), account, id],
    )?;
    Ok(n > 0)
}

/// Spam and trash stay out of the index, as they stay out of messages.list.
pub fn excluded(labels: &[String]) -> bool {
    labels.iter().any(|l| l == "SPAM" || l == "TRASH")
}

/// One result row as JSON, without the body.
fn row_json(r: &rusqlite::Row) -> rusqlite::Result<serde_json::Map<String, Value>> {
    let date_ms: i64 = r.get("date_ms")?;
    let labels: String = r.get("labels")?;
    let mut o = serde_json::Map::new();
    o.insert("account".into(), json!(r.get::<_, String>("account")?));
    o.insert("id".into(), json!(r.get::<_, String>("id")?));
    o.insert("thread_id".into(), json!(r.get::<_, String>("thread_id")?));
    o.insert("date".into(), json!(iso(date_ms)));
    o.insert("from".into(), json!(r.get::<_, String>("from_addr")?));
    o.insert("to".into(), json!(r.get::<_, String>("to_addr")?));
    let cc: String = r.get("cc_addr")?;
    if !cc.is_empty() {
        o.insert("cc".into(), json!(cc));
    }
    o.insert("subject".into(), json!(r.get::<_, String>("subject")?));
    o.insert(
        "labels".into(),
        json!(labels.split_whitespace().collect::<Vec<_>>()),
    );
    let att: String = r.get("attachments")?;
    if !att.is_empty() {
        o.insert("attachments".into(), json!(att));
    }
    o.insert("snippet".into(), json!(r.get::<_, String>("snippet")?));
    Ok(o)
}

pub fn iso(ms: i64) -> String {
    chrono::DateTime::from_timestamp_millis(ms)
        .map(|d| {
            d.with_timezone(&chrono::Local)
                .format("%Y-%m-%d %H:%M")
                .to_string()
        })
        .unwrap_or_default()
}

const COLS: &str = "m.rowid, m.account, m.id, m.thread_id, m.date_ms, m.from_addr, m.to_addr, \
                    m.cc_addr, m.subject, m.snippet, m.labels, m.attachments";

impl Store {
    /// Every message of a thread, oldest first, bodies included. `id` is a thread
    /// id or the id of any message in it.
    pub fn thread(&self, id: &str, account: Option<&str>) -> Result<Value> {
        let key: Option<(String, String)> = self
            .db
            .query_row(
                "SELECT account, thread_id FROM messages WHERE (thread_id = ?1 OR id = ?1) \
                 AND (?2 IS NULL OR account = ?2) LIMIT 1",
                params![id, account],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        let Some((account, thread)) = key else {
            anyhow::bail!("no thread or message {id} in the mail index");
        };
        let mut st = self.db.prepare(&format!(
            "SELECT {COLS}, fts.body FROM messages m JOIN fts ON fts.rowid = m.rowid \
             WHERE m.account = ? AND m.thread_id = ? ORDER BY m.date_ms"
        ))?;
        let mut messages: Vec<Value> = st
            .query_map(params![account, thread], |r| {
                let mut o = row_json(r)?;
                o.remove("snippet");
                o.insert("body".into(), json!(r.get::<_, String>("body")?));
                Ok(Value::Object(o))
            })?
            .collect::<rusqlite::Result<_>>()?;
        name_labels(&self.db, &mut messages)?;
        Ok(json!({"account": account, "thread_id": thread, "messages": messages}))
    }

    /// Everyone the index has an address for: messages from them, messages from
    /// the account to them, threads where both wrote. Own addresses are left out.
    pub fn people(
        &self,
        account: Option<&str>,
        filter: Option<&str>,
        n: usize,
    ) -> Result<Vec<Value>> {
        let like = filter.map(|f| format!("%{}%", f.to_lowercase()));
        let mut st = self.db.prepare(
            "WITH mine AS (SELECT DISTINCT account, thread_id FROM messages \
                           WHERE labels LIKE '% SENT %' AND (?1 IS NULL OR account = ?1)), \
                  own AS (SELECT email FROM accounts WHERE email IS NOT NULL \
                          UNION SELECT a.email FROM addrs a JOIN messages m ON m.rowid = a.msg \
                          WHERE a.role = 'from' AND m.labels LIKE '% SENT %') \
             SELECT a.email, max(a.name), \
               sum(a.role = 'from' AND m.labels NOT LIKE '% SENT %') AS wrote, \
               sum(a.role IN ('to', 'cc') AND m.labels LIKE '% SENT %') AS got, \
               count(DISTINCT CASE WHEN a.role = 'from' AND m.labels NOT LIKE '% SENT %' \
                     AND (m.account, m.thread_id) IN mine THEN m.account || m.thread_id END) AS two_way, \
               max(m.date_ms) AS last, group_concat(DISTINCT m.account) \
             FROM addrs a JOIN messages m ON m.rowid = a.msg \
             WHERE (?1 IS NULL OR m.account = ?1) AND a.email NOT IN own \
               AND (?2 IS NULL OR lower(a.email) LIKE ?2 OR lower(a.name) LIKE ?2) \
             GROUP BY a.email \
             ORDER BY two_way DESC, got DESC, wrote DESC, last DESC LIMIT ?3",
        )?;
        let out = st
            .query_map(params![account, like, n as i64], |r| {
                Ok(json!({
                    "email": r.get::<_, String>(0)?,
                    "name": r.get::<_, Option<String>>(1)?.unwrap_or_default(),
                    "wrote": r.get::<_, i64>(2)?,
                    "got": r.get::<_, i64>(3)?,
                    "two_way_threads": r.get::<_, i64>(4)?,
                    "last": iso(r.get(5)?),
                    "accounts": r.get::<_, String>(6)?,
                }))
            })?
            .collect::<rusqlite::Result<_>>()?;
        Ok(out)
    }

    pub fn stats(&self) -> Result<Vec<Value>> {
        let mut st = self.db.prepare(
            "SELECT a.account, a.email, a.history_id, a.full_done, a.synced_at, \
             (SELECT count(*) FROM messages m WHERE m.account = a.account), \
             (SELECT count(*) FROM pending p WHERE p.account = a.account) \
             FROM accounts a ORDER BY a.account",
        )?;
        let out = st
            .query_map([], |r| {
                Ok(json!({
                    "account": r.get::<_, String>(0)?,
                    "email": r.get::<_, Option<String>>(1)?,
                    "history_id": r.get::<_, Option<i64>>(2)?,
                    "full_import_done": r.get::<_, i64>(3)? != 0,
                    "synced_at": r.get::<_, Option<i64>>(4)?
                        .and_then(|t| chrono::DateTime::from_timestamp(t, 0))
                        .map(|d| d.with_timezone(&chrono::Local).format("%Y-%m-%d %H:%M").to_string()),
                    "messages": r.get::<_, i64>(5)?,
                    "pending": r.get::<_, i64>(6)?,
                }))
            })?
            .collect::<rusqlite::Result<_>>()?;
        Ok(out)
    }
}

pub(super) fn search_rows(
    db: &Connection,
    expr: Option<&str>,
    filters: &str,
    args: &[Sql],
    n: usize,
) -> Result<Vec<Value>> {
    // Filters bind with anonymous `?`, in the order of `args`, after the MATCH.
    // Two passes, as fts.rs does: rank from the index alone, then read the rows
    // that made the cut (a snippet() in the ranking query reads every body).
    let Some(expr) = expr else {
        let sql = format!(
            "SELECT {COLS} FROM messages m WHERE 1 {filters} ORDER BY m.date_ms DESC LIMIT {n}"
        );
        let mut st = db.prepare(&sql)?;
        let mut out: Vec<Value> = st
            .query_map(params_from_iter(args), |r| row_json(r).map(Value::Object))?
            .collect::<rusqlite::Result<_>>()?;
        name_labels(db, &mut out)?;
        return Ok(out);
    };
    let sql = format!(
        "SELECT m.rowid, {BM25} AS rank FROM fts JOIN messages m ON m.rowid = fts.rowid \
         WHERE fts MATCH ? {filters} ORDER BY rank LIMIT {n}"
    );
    let mut all: Vec<Sql> = vec![Sql::Text(expr.to_string())];
    all.extend(args.iter().cloned());
    let ranked: Vec<(i64, f64)> = {
        let mut st = db.prepare(&sql)?;
        st.query_map(params_from_iter(&all), |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?
    };
    let mut st = db.prepare(&format!(
        "SELECT {COLS}, snippet(fts, 2, '[', ']', '…', 16) AS hit FROM messages m \
         JOIN fts ON fts.rowid = m.rowid WHERE fts MATCH ?1 AND m.rowid = ?2"
    ))?;
    let mut out = Vec::new();
    for (rowid, rank) in ranked {
        let row = st
            .query_row(params![expr, rowid], |r| {
                let mut o = row_json(r)?;
                let hit: String = r.get("hit")?;
                if hit.contains('[') {
                    o.insert("snippet".into(), json!(hit));
                }
                Ok(o)
            })
            .optional()?;
        if let Some(mut o) = row {
            o.insert("score".into(), json!((-rank * 1000.0).round() / 1000.0));
            out.push(Value::Object(o));
        }
    }
    name_labels(db, &mut out)?;
    Ok(out)
}

/// User labels by name (`Label_14` → `Clients/Acme`); system ids stay as they are.
fn name_labels(db: &Connection, rows: &mut [Value]) -> Result<()> {
    let mut st = db.prepare("SELECT account, id, name FROM labels")?;
    let names: std::collections::HashMap<(String, String), String> = st
        .query_map([], |r| Ok(((r.get(0)?, r.get(1)?), r.get(2)?)))?
        .collect::<rusqlite::Result<_>>()?;
    for row in rows {
        let account = row["account"].as_str().unwrap_or("").to_string();
        if let Some(labels) = row.get_mut("labels").and_then(Value::as_array_mut) {
            for l in labels.iter_mut() {
                if let Some(name) = l
                    .as_str()
                    .and_then(|id| names.get(&(account.clone(), id.to_string())))
                {
                    *l = json!(name);
                }
            }
        }
    }
    Ok(())
}
