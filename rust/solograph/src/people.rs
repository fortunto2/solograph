//! The user's people graph: the SQLite file 6-crm's peoplegraph builds
//! (`people/.graph/people.db`), searched read-only. The schema belongs to
//! 6-crm (graph.py); nothing here writes to it.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use rusqlite::{Connection, OpenFlags};
use serde_json::{Map, Value, json};

use crate::paths::{env_path, home};

/// SOLOGRAPH_PEOPLE_DB, else 6-crm's default location.
pub fn db_path() -> PathBuf {
    env_path("SOLOGRAPH_PEOPLE_DB")
        .unwrap_or_else(|| home().join("startups/solopreneur/6-crm/people/.graph/people.db"))
}

/// What a query word must contain: its stem when the stem is a prefix of the
/// word ("идрисова" → "идрисов", "founders" → "founder"), else the word itself
/// ("security" stems to "secur", still a prefix; "company" to "compani", not one).
fn needle(word: &str) -> String {
    let w = word.to_lowercase();
    let cyrillic = w.chars().any(|c| ('а'..='я').contains(&c) || c == 'ё');
    let stem = if cyrillic {
        crate::stem::russian(&w)
    } else {
        crate::stem::english(&w)
    };
    if stem.chars().count() >= 3 && w.starts_with(&stem) {
        stem
    } else {
        w
    }
}

fn iso_date(unix: Option<i64>) -> Value {
    unix.filter(|t| *t > 0)
        .and_then(|t| chrono::DateTime::from_timestamp(t, 0))
        .map_or(Value::Null, |d| json!(d.date_naive().to_string()))
}

fn json_col(s: Option<String>) -> Value {
    s.and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or(Value::Null)
}

/// People whose name, other names or `about` contain every word of `query`
/// (case-insensitive, stemmed), optionally only those with `source` in their
/// sources. Most identities and mail first, then the most recent.
pub fn search(db: &Path, query: &str, n: usize, source: Option<&str>) -> Result<Vec<Value>> {
    if !db.exists() {
        bail!(
            "no people graph at {} (built by 6-crm's peoplegraph; set SOLOGRAPH_PEOPLE_DB to another file)",
            db.display()
        );
    }
    let conn = Connection::open_with_flags(
        db,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    let needles: Vec<String> = query.split_whitespace().map(needle).collect();
    let source = source.map(str::to_lowercase);

    let mut counts: HashMap<i64, i64> = HashMap::new();
    {
        let mut st = conn.prepare("SELECT pid, count(*) FROM identity GROUP BY pid")?;
        let rows = st.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?)))?;
        for row in rows {
            let (pid, c) = row?;
            counts.insert(pid, c);
        }
    }

    struct Hit {
        pid: i64,
        mail: i64,
        last: i64,
        row: Map<String, Value>,
    }
    let mut hits: Vec<Hit> = Vec::new();
    let mut st = conn.prepare(
        "SELECT pid, slug, name, names, sources, mail, last, tier, owe, about FROM person",
    )?;
    let mut rows = st.query([])?;
    while let Some(r) = rows.next()? {
        let name: Option<String> = r.get(2)?;
        let names: Option<String> = r.get(3)?;
        let about: Option<String> = r.get(9)?;
        let hay = format!(
            "{} {} {}",
            name.as_deref().unwrap_or(""),
            names.as_deref().unwrap_or(""),
            about.as_deref().unwrap_or("")
        )
        .to_lowercase();
        if !needles.iter().all(|w| hay.contains(w.as_str())) {
            continue;
        }
        let sources = json_col(r.get(4)?);
        if let Some(want) = &source {
            let has = sources.as_array().is_some_and(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .any(|s| s.to_lowercase() == *want)
            });
            if !has {
                continue;
            }
        }
        let pid: i64 = r.get(0)?;
        let mail: i64 = r.get::<_, Option<i64>>(5)?.unwrap_or(0);
        let last: Option<i64> = r.get(6)?;
        let mut row = Map::new();
        row.insert("name".into(), json!(name));
        row.insert("slug".into(), json!(r.get::<_, Option<String>>(1)?));
        row.insert("about".into(), json!(about));
        row.insert("sources".into(), sources);
        row.insert("mail".into(), json!(mail));
        row.insert("last".into(), iso_date(last));
        row.insert("tier".into(), json!(r.get::<_, Option<String>>(7)?));
        row.insert("owe".into(), json!(r.get::<_, Option<String>>(8)?));
        hits.push(Hit {
            pid,
            mail,
            last: last.unwrap_or(0),
            row,
        });
    }
    let ids = |h: &Hit| counts.get(&h.pid).copied().unwrap_or(0);
    hits.sort_by_key(|h| std::cmp::Reverse((ids(h), h.mail, h.last)));
    hits.truncate(n);

    let mut st =
        conn.prepare("SELECT kind, value FROM identity WHERE pid = ?1 ORDER BY kind, value")?;
    hits.into_iter()
        .map(|mut h| {
            let mut by_kind: Map<String, Value> = Map::new();
            let rows = st.query_map([h.pid], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })?;
            for row in rows {
                let (kind, value) = row?;
                if let Value::Array(a) = by_kind.entry(kind).or_insert_with(|| json!([])) {
                    a.push(json!(value));
                }
            }
            h.row.insert("identities".into(), Value::Object(by_kind));
            Ok(Value::Object(h.row))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A people.db with the columns graph.py writes, and three people.
    fn fixture(path: &Path) {
        let c = Connection::open(path).unwrap();
        c.execute_batch(
            "CREATE TABLE person(pid INTEGER PRIMARY KEY, slug TEXT, name TEXT, names TEXT, sources TEXT,
                mail INTEGER, last INTEGER, tier TEXT, birthday TEXT, owe TEXT, about TEXT);
             CREATE TABLE identity(pid INTEGER, kind TEXT, value TEXT);
             INSERT INTO person VALUES
               (1, 'ivan-petrov', 'Ivan Petrov', '[\"Иван Петров\"]', '[\"linkedin\"]', 0, 1700000000, NULL, NULL, NULL,
                'CISO @ Acme Security · Berlin · LinkedIn since 2020-01-02'),
               (2, 'olga-idrisova', 'Ольга Идрисова', '[]', '[\"telegram\", \"gmail-gws-sd\"]', 12, 1760000000, 'A', NULL, 'intro',
                'Product lead · met: Istanbul'),
               (3, 'bob-sec', 'Bob Stone', '[]', '[\"gmail-gws-sd\"]', 3, 1750000000, NULL, NULL, NULL,
                'Head of security, Wallarm');
             INSERT INTO identity VALUES
               (1, 'linkedin', 'https://www.linkedin.com/in/ivanp'),
               (1, 'email', 'ivan@acme.io'), (1, 'email', 'i.petrov@gmail.com'),
               (2, 'telegram', '@olga'),
               (3, 'email', 'bob@wallarm.com');",
        )
        .unwrap();
    }

    fn names(hits: &[Value]) -> Vec<&str> {
        hits.iter().map(|h| h["name"].as_str().unwrap()).collect()
    }

    #[test]
    fn finds_by_a_word_in_about_and_not_by_an_absent_one() {
        let t = tempfile::tempdir().unwrap();
        let db = t.path().join("people.db");
        fixture(&db);
        let hits = search(&db, "CISO berlin", 10, None).unwrap();
        assert_eq!(names(&hits), ["Ivan Petrov"]);
        let h = &hits[0];
        assert_eq!(h["identities"]["email"].as_array().unwrap().len(), 2);
        assert_eq!(
            h["identities"]["linkedin"][0],
            "https://www.linkedin.com/in/ivanp"
        );
        assert_eq!(h["last"], "2023-11-14");
        assert!(search(&db, "CISO paris", 10, None).unwrap().is_empty());
        assert!(search(&db, "blockchain", 10, None).unwrap().is_empty());
    }

    #[test]
    fn every_word_cyrillic_names_stems_ranking_and_source() {
        let t = tempfile::tempdir().unwrap();
        let db = t.path().join("people.db");
        fixture(&db);
        // Cyrillic case-folds and stems: "Идрисовой" finds "Идрисова".
        assert_eq!(
            names(&search(&db, "идрисовой", 10, None).unwrap()),
            ["Ольга Идрисова"]
        );
        // Other names count: the Cyrillic spelling of a Latin name.
        assert_eq!(
            names(&search(&db, "Иван", 10, None).unwrap()),
            ["Ivan Petrov"]
        );
        // More identities first: Ivan (3) before Bob (1), though Bob has more mail.
        assert_eq!(
            names(&search(&db, "security", 10, None).unwrap()),
            ["Ivan Petrov", "Bob Stone"]
        );
        assert_eq!(
            names(&search(&db, "security", 10, Some("gmail-gws-sd")).unwrap()),
            ["Bob Stone"]
        );
        assert_eq!(search(&db, "security", 1, None).unwrap().len(), 1);
    }

    #[test]
    fn a_missing_file_is_an_error_not_an_empty_answer() {
        let e = search(Path::new("/nonexistent/people.db"), "x", 10, None).unwrap_err();
        assert!(e.to_string().contains("no people graph"), "{e}");
    }
}
