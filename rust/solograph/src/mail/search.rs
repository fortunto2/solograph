//! A search the way Gmail's box reads it: free words plus `from:`, `to:`,
//! `label:`, `in:`, `is:`, `has:attachment`, `after:`/`before:` (YYYY-MM-DD),
//! `newer_than:`/`older_than:` (7d, 2m, 1y), `account:`. Words go to FTS5 (BM25
//! over stems, every word first, any word when that finds nothing); operators
//! become SQL filters. Operators alone list the newest messages that pass.

use anyhow::{Result, bail};
use rusqlite::{Connection, types::Value as Sql};
use serde_json::Value;

use super::store::search_rows;
use crate::text::{all_terms, match_expression};

#[derive(Debug, Default)]
pub struct Query {
    pub words: Vec<String>,
    filters: String,
    args: Vec<Sql>,
}

/// Words, with `op:"two words"` and `"a phrase"` kept as one token.
fn tokens(q: &str) -> Vec<String> {
    let mut out = Vec::new();
    let (mut cur, mut quoted) = (String::new(), false);
    for c in q.chars() {
        match c {
            '"' => quoted = !quoted,
            c if c.is_whitespace() && !quoted => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// `YYYY-MM-DD` or `YYYY/MM/DD`, local midnight, as epoch ms.
fn day_ms(s: &str) -> Result<i64> {
    let d = chrono::NaiveDate::parse_from_str(&s.replace('/', "-"), "%Y-%m-%d")
        .map_err(|_| anyhow::anyhow!("not a date (YYYY-MM-DD): {s}"))?;
    let t = d.and_hms_opt(0, 0, 0).expect("midnight exists");
    Ok(t.and_local_timezone(chrono::Local)
        .earliest()
        .map_or_else(|| t.and_utc().timestamp_millis(), |l| l.timestamp_millis()))
}

/// `7d`, `2w`, `3m`, `1y` back from now, as epoch ms.
fn ago_ms(s: &str, now_ms: i64) -> Result<i64> {
    let (n, unit) = s.split_at(s.len().saturating_sub(1));
    let n: i64 = n
        .parse()
        .map_err(|_| anyhow::anyhow!("not a period (7d, 2w, 3m, 1y): {s}"))?;
    let days = match unit {
        "d" => n,
        "w" => n * 7,
        "m" => n * 30,
        "y" => n * 365,
        _ => bail!("not a period (7d, 2w, 3m, 1y): {s}"),
    };
    Ok(now_ms - days * 86_400_000)
}

impl Query {
    pub fn parse(q: &str, account: Option<&str>, now_ms: i64) -> Result<Self> {
        let mut out = Self::default();
        if let Some(a) = account {
            out.filter(" AND m.account = ?", [a.to_string().into()]);
        }
        for t in tokens(q) {
            let Some((op, v)) = t.split_once(':').filter(|(op, v)| {
                !v.is_empty() && op.chars().all(|c| c.is_ascii_alphabetic() || c == '_')
            }) else {
                out.words.push(t);
                continue;
            };
            let like = format!("%{}%", v.to_lowercase());
            match op.to_lowercase().as_str() {
                "from" => out.filter(
                    " AND EXISTS (SELECT 1 FROM addrs a WHERE a.msg = m.rowid AND a.role = 'from' \
                     AND (lower(a.email) LIKE ? OR lower(a.name) LIKE ?))",
                    [like.clone().into(), like.into()],
                ),
                "to" | "cc" => out.filter(
                    " AND EXISTS (SELECT 1 FROM addrs a WHERE a.msg = m.rowid AND a.role IN ('to', 'cc') \
                     AND (lower(a.email) LIKE ? OR lower(a.name) LIKE ?))",
                    [like.clone().into(), like.into()],
                ),
                "label" | "in" | "is" => out.label(v),
                "has" if v.eq_ignore_ascii_case("attachment") => {
                    out.filters.push_str(" AND m.attachments != ''");
                }
                "after" | "since" => out.filter(" AND m.date_ms >= ?", [day_ms(v)?.into()]),
                "before" | "until" => out.filter(" AND m.date_ms < ?", [day_ms(v)?.into()]),
                "newer_than" => out.filter(" AND m.date_ms >= ?", [ago_ms(v, now_ms)?.into()]),
                "older_than" => out.filter(" AND m.date_ms < ?", [ago_ms(v, now_ms)?.into()]),
                "account" => out.filter(" AND m.account = ?", [v.to_string().into()]),
                "thread" => out.filter(" AND m.thread_id = ?", [v.to_string().into()]),
                // Not an operator we know (a URL, "Re:"): a word.
                _ => out.words.push(t),
            }
        }
        Ok(out)
    }

    fn filter<const N: usize>(&mut self, sql: &str, args: [Sql; N]) {
        self.filters.push_str(sql);
        self.args.extend(args);
    }

    /// `label:Clients`, `in:inbox`, `is:unread`: a system label by id, a user label
    /// by name or id, any case. `in:anywhere` is no filter.
    fn label(&mut self, v: &str) {
        let up = v.to_uppercase();
        if up == "ANYWHERE" || up == "ALL" {
            return;
        }
        self.filter(
            " AND (m.labels LIKE ? OR EXISTS (SELECT 1 FROM labels l WHERE l.account = m.account \
             AND lower(l.name) = ? AND m.labels LIKE '% ' || l.id || ' %'))",
            [format!("% {up} %").into(), v.to_lowercase().into()],
        );
    }

    pub fn run(&self, db: &Connection, n: usize) -> Result<Vec<Value>> {
        let text = self.words.join(" ");
        let strict = all_terms(&text);
        if strict.is_empty() {
            return search_rows(db, None, &self.filters, &self.args, n);
        }
        let hits = search_rows(db, Some(&strict), &self.filters, &self.args, n)?;
        let loose = match_expression(&text);
        if !hits.is_empty() || loose == strict {
            return Ok(hits);
        }
        search_rows(db, Some(&loose), &self.filters, &self.args, n)
    }
}
