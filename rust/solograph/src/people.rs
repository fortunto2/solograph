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

/// A text as its words, lowercase: "CISO, Berlin" is `ciso` and `berlin`.
fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(String::from)
        .collect()
}

/// How a query word meets a person's words: 2 a whole word or the start of one, 1 the
/// inside of one (5 letters and more), 0 not at all. A word of three letters or fewer
/// must be the whole word: "CTO" was every "Director".
fn meets(raw: &str, needle: &str, hay: &[String]) -> u8 {
    let n = raw.chars().count();
    if hay.iter().any(|w| w == raw) || (n > 3 && hay.iter().any(|w| w.starts_with(needle))) {
        2
    } else if n >= 5 && hay.iter().any(|w| w.contains(needle)) {
        1
    } else {
        0
    }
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

/// What to look for: every word of `text`, at most `n` hits, optionally only people from
/// `source` and only this warm ("hot", "warm" = warm or hot, "cold").
pub struct Query<'a> {
    pub text: &'a str,
    pub n: usize,
    pub source: Option<&'a str>,
    pub warmth: Option<&'a str>,
}

/// `pid -> text` from a two-column query, for the search haystack.
fn text_by_pid(conn: &Connection, sql: &str) -> Result<HashMap<i64, String>> {
    let mut st = conn.prepare(sql)?;
    let rows = st.query_map([], |r| {
        Ok((r.get::<_, i64>(0)?, r.get::<_, Option<String>>(1)?))
    })?;
    let mut out = HashMap::new();
    for row in rows {
        let (pid, t) = row?;
        out.insert(pid, t.unwrap_or_default());
    }
    Ok(out)
}

fn warm_rank(w: Option<&str>) -> u8 {
    match w {
        Some("hot") => 2,
        Some("warm") => 1,
        _ => 0,
    }
}

fn warmth_ok(want: Option<&str>, have: Option<&str>) -> bool {
    match want {
        None => true,
        Some("warm") => warm_rank(have) >= 1,
        Some(w) => have == Some(w),
    }
}

/// The graph's schema version 2 (6-crm, Dec 2026) adds warmth, channel, place, tz and comms
/// to `person`, and the origin, channel and org tables. A version 1 file still answers.
fn has_crm(conn: &Connection) -> Result<bool> {
    Ok(conn.query_row("PRAGMA user_version", [], |r| r.get::<_, i64>(0))? >= 2)
}

struct Hit {
    pid: i64,
    rank: (u8, u8, i64, i64, i64),
    row: Map<String, Value>,
}

/// People whose name, other names, `about`, place, companies or where he knows them from
/// contain every word of the query (case-insensitive, stemmed). Those who have each as a
/// word or its start come before those with one inside a word; then hot, warm, cold;
/// within each, most identities and mail, then the most recent.
pub fn search(db: &Path, q: &Query) -> Result<Vec<Value>> {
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
    let crm = has_crm(&conn)?;
    let needles: Vec<(String, String)> = words(q.text)
        .into_iter()
        .map(|w| {
            let n = needle(&w);
            (w, n)
        })
        .collect();
    let source = q.source.map(str::to_lowercase);
    let counts: HashMap<i64, i64> = text_by_pid(
        &conn,
        "SELECT pid, CAST(count(*) AS TEXT) FROM identity GROUP BY pid",
    )?
    .into_iter()
    .map(|(k, v)| (k, v.parse().unwrap_or(0)))
    .collect();
    // Script-insensitive keys ("idrisov bulat" for "Булат Идрисов"), written by graph.py since v1.
    let keys = text_by_pid(
        &conn,
        "SELECT pid, group_concat(key, ' ') FROM person_key GROUP BY pid",
    )
    .unwrap_or_default();
    let (origins, orgs) = if crm {
        (
            text_by_pid(
                &conn,
                "SELECT pid, group_concat(name, ' | ') FROM origin GROUP BY pid",
            )?,
            text_by_pid(
                &conn,
                "SELECT CAST(l.src AS INTEGER), group_concat(coalesce(o.name, l.dst), ' | ') FROM link l \
                 LEFT JOIN org o ON o.slug = l.dst WHERE l.src_kind = 'person' AND l.dst_kind = 'org' GROUP BY l.src",
            )?,
        )
    } else {
        Default::default()
    };
    let extra = if crm {
        "warmth, warm_why, channel, place, tz, comms"
    } else {
        "NULL, NULL, NULL, NULL, NULL, NULL"
    };
    let mut st = conn.prepare(&format!(
        "SELECT pid, slug, name, names, sources, mail, last, tier, owe, about, {extra} FROM person"
    ))?;
    let mut hits: Vec<Hit> = Vec::new();
    let mut rows = st.query([])?;
    while let Some(r) = rows.next()? {
        let pid: i64 = r.get(0)?;
        let text = |i: usize| -> rusqlite::Result<Option<String>> { r.get(i) };
        let (name, about, place) = (text(2)?, text(9)?, text(13)?);
        let hay = words(
            &[
                name.as_deref(),
                text(3)?.as_deref(),
                about.as_deref(),
                place.as_deref(),
                origins.get(&pid).map(String::as_str),
                orgs.get(&pid).map(String::as_str),
                keys.get(&pid).map(String::as_str),
            ]
            .map(Option::unwrap_or_default)
            .join(" "),
        );
        let fit = needles.iter().map(|(w, n)| meets(w, n, &hay)).min();
        let fit = fit.unwrap_or(2);
        if fit == 0 {
            continue;
        }
        let warmth = text(10)?;
        if !warmth_ok(q.warmth, warmth.as_deref()) {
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
        let mail: i64 = r.get::<_, Option<i64>>(5)?.unwrap_or(0);
        let last: Option<i64> = r.get(6)?;
        let mut row = Map::new();
        row.insert("name".into(), json!(name));
        row.insert("slug".into(), json!(text(1)?));
        row.insert("about".into(), json!(about));
        row.insert("sources".into(), sources);
        row.insert("mail".into(), json!(mail));
        row.insert("last".into(), iso_date(last));
        row.insert("tier".into(), json!(text(7)?));
        row.insert("owe".into(), json!(text(8)?));
        if crm {
            row.insert("warmth".into(), json!(warmth));
            row.insert("warm_why".into(), json!(text(11)?));
            row.insert("channel".into(), json!(text(12)?));
            row.insert("place".into(), json!(place));
            row.insert("tz".into(), json!(text(14)?));
            row.insert("comms".into(), json_col(text(15)?));
        }
        let rank = (
            fit,
            warm_rank(warmth.as_deref()),
            counts.get(&pid).copied().unwrap_or(0),
            mail,
            last.unwrap_or(0),
        );
        hits.push(Hit { pid, rank, row });
    }
    hits.sort_by_key(|h| std::cmp::Reverse(h.rank));
    hits.truncate(q.n);
    hits.into_iter().map(|h| finish(&conn, crm, h)).collect()
}

/// A hit's identities by kind, and with the CRM layer: where he knows them from and
/// their companies.
fn finish(conn: &Connection, crm: bool, mut h: Hit) -> Result<Value> {
    let pairs = |sql: &str| -> Result<Vec<(String, String)>> {
        let mut st = conn.prepare_cached(sql)?;
        let rows = st.query_map([h.pid], |r| {
            Ok((
                r.get::<_, Option<String>>(0)?.unwrap_or_default(),
                r.get::<_, Option<String>>(1)?.unwrap_or_default(),
            ))
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    };
    let mut by_kind: Map<String, Value> = Map::new();
    for (kind, value) in
        pairs("SELECT kind, value FROM identity WHERE pid = ?1 ORDER BY kind, value")?
    {
        if let Value::Array(a) = by_kind.entry(kind).or_insert_with(|| json!([])) {
            a.push(json!(value));
        }
    }
    h.row.insert("identities".into(), Value::Object(by_kind));
    if crm {
        let from: Vec<Value> = pairs("SELECT how, name FROM origin WHERE pid = ?1 LIMIT 6")?
            .into_iter()
            .map(|(how, name)| json!(format!("{how}: {name}")))
            .collect();
        h.row.insert("from".into(), json!(from));
        let orgs: Vec<Value> = pairs(
            "SELECT coalesce(o.name, l.dst), l.context FROM link l LEFT JOIN org o ON o.slug = l.dst \
             WHERE l.src_kind = 'person' AND l.src = CAST(?1 AS TEXT) AND l.dst_kind = 'org'",
        )?
        .into_iter()
        .map(|(name, role)| json!({"name": name, "role": role}))
        .collect();
        h.row.insert("orgs".into(), json!(orgs));
    }
    Ok(Value::Object(h.row))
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
             CREATE TABLE person_key(pid INTEGER, key TEXT);
             INSERT INTO person_key VALUES (2, 'idrisova olga');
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

    fn find(db: &Path, text: &str, n: usize, source: Option<&str>) -> Result<Vec<Value>> {
        search(
            db,
            &Query {
                text,
                n,
                source,
                warmth: None,
            },
        )
    }

    fn names(hits: &[Value]) -> Vec<&str> {
        hits.iter().map(|h| h["name"].as_str().unwrap()).collect()
    }

    #[test]
    fn finds_by_a_word_in_about_and_not_by_an_absent_one() {
        let t = tempfile::tempdir().unwrap();
        let db = t.path().join("people.db");
        fixture(&db);
        let hits = find(&db, "CISO berlin", 10, None).unwrap();
        assert_eq!(names(&hits), ["Ivan Petrov"]);
        let h = &hits[0];
        assert_eq!(h["identities"]["email"].as_array().unwrap().len(), 2);
        assert_eq!(
            h["identities"]["linkedin"][0],
            "https://www.linkedin.com/in/ivanp"
        );
        assert_eq!(h["last"], "2023-11-14");
        assert!(find(&db, "CISO paris", 10, None).unwrap().is_empty());
        assert!(find(&db, "blockchain", 10, None).unwrap().is_empty());
    }

    #[test]
    fn every_word_cyrillic_names_stems_ranking_and_source() {
        let t = tempfile::tempdir().unwrap();
        let db = t.path().join("people.db");
        fixture(&db);
        // Cyrillic case-folds and stems: "Идрисовой" finds "Идрисова".
        assert_eq!(
            names(&find(&db, "идрисовой", 10, None).unwrap()),
            ["Ольга Идрисова"]
        );
        // The other script finds them too, through graph.py's name keys.
        assert_eq!(
            names(&find(&db, "Idrisova", 10, None).unwrap()),
            ["Ольга Идрисова"]
        );
        // Other names count: the Cyrillic spelling of a Latin name.
        assert_eq!(
            names(&find(&db, "Иван", 10, None).unwrap()),
            ["Ivan Petrov"]
        );
        // More identities first: Ivan (3) before Bob (1), though Bob has more mail.
        assert_eq!(
            names(&find(&db, "security", 10, None).unwrap()),
            ["Ivan Petrov", "Bob Stone"]
        );
        assert_eq!(
            names(&find(&db, "security", 10, Some("gmail-gws-sd")).unwrap()),
            ["Bob Stone"]
        );
        assert_eq!(find(&db, "security", 1, None).unwrap().len(), 1);
    }

    #[test]
    fn a_missing_file_is_an_error_not_an_empty_answer() {
        let e = find(Path::new("/nonexistent/people.db"), "x", 10, None).unwrap_err();
        assert!(e.to_string().contains("no people graph"), "{e}");
    }

    /// The CRM layer (schema version 2): warmth ranks and filters, and an event he knows
    /// someone from, their place or company finds them.
    #[test]
    fn crm_layer_ranks_by_warmth_and_searches_where_from() {
        let t = tempfile::tempdir().unwrap();
        let db = t.path().join("people.db");
        fixture(&db);
        let c = Connection::open(&db).unwrap();
        c.execute_batch(
            "ALTER TABLE person ADD COLUMN warmth TEXT; ALTER TABLE person ADD COLUMN warm_why TEXT;
             ALTER TABLE person ADD COLUMN channel TEXT; ALTER TABLE person ADD COLUMN place TEXT;
             ALTER TABLE person ADD COLUMN tz TEXT; ALTER TABLE person ADD COLUMN comms TEXT;
             CREATE TABLE origin(pid INTEGER, kind TEXT, name TEXT, how TEXT, date TEXT);
             CREATE TABLE org(slug TEXT PRIMARY KEY, name TEXT, domains TEXT, client TEXT, people INTEGER);
             CREATE TABLE link(src_kind TEXT, src TEXT, rel TEXT, dst_kind TEXT, dst TEXT, context TEXT, date TEXT, via TEXT);
             UPDATE person SET warmth = 'cold' WHERE pid = 1;
             UPDATE person SET warmth = 'hot', warm_why = 'two-way telegram', channel = 'telegram',
               place = 'Antalya', tz = 'Europe/Istanbul', comms = '{\"address\": \"ты\"}' WHERE pid = 3;
             INSERT INTO origin VALUES (1, 'event', 'AI Insiders #SFTechWeek', 'rsvp', '');
             INSERT INTO org VALUES ('wallarm', 'Wallarm', '[]', NULL, 1);
             INSERT INTO link VALUES ('person', '3', 'works_at', 'org', 'wallarm', 'Head of security', '', 'headline');
             PRAGMA user_version = 2;",
        )
        .unwrap();
        drop(c);
        // Bob is hot, so he now comes before Ivan, who has more identities but is cold.
        assert_eq!(
            names(&find(&db, "security", 10, None).unwrap()),
            ["Bob Stone", "Ivan Petrov"]
        );
        let q = |text, warmth| {
            search(
                &db,
                &Query {
                    text,
                    n: 10,
                    source: None,
                    warmth,
                },
            )
            .unwrap()
        };
        assert_eq!(names(&q("security", Some("warm"))), ["Bob Stone"]);
        assert_eq!(names(&q("security", Some("cold"))), ["Ivan Petrov"]);
        let ivan = q("sftechweek", None);
        assert_eq!(names(&ivan), ["Ivan Petrov"]);
        assert_eq!(ivan[0]["from"][0], "rsvp: AI Insiders #SFTechWeek");
        let bob = q("antalya", None);
        assert_eq!(bob[0]["tz"], "Europe/Istanbul");
        assert_eq!(bob[0]["comms"]["address"], "ты");
        assert_eq!(bob[0]["orgs"][0]["name"], "Wallarm");
        assert!(q("paris", None).is_empty());
    }

    #[test]
    fn a_short_word_is_a_whole_word_and_punctuation_is_none() {
        let t = tempfile::tempdir().unwrap();
        let db = t.path().join("people.db");
        fixture(&db);
        Connection::open(&db)
            .unwrap()
            .execute_batch(
                "INSERT INTO person VALUES
                   (4, 'dir', 'Dana Dir', '[]', '[\"linkedin\"]', 9, 1760000000, NULL, NULL, NULL, 'Director of sales'),
                   (5, 'cto', 'Carl Cee', '[]', '[\"linkedin\"]', 0, 1, NULL, NULL, NULL, 'CTO/co-founder, cybersecurity');",
            )
            .unwrap();
        assert_eq!(names(&find(&db, "CTO", 10, None).unwrap()), ["Carl Cee"]);
        // "sales" only starts with it.
        assert!(names(&find(&db, "sal", 10, None).unwrap()).is_empty());
        assert_eq!(
            names(&find(&db, "CISO, Berlin", 10, None).unwrap()),
            ["Ivan Petrov"]
        );
        // "security" inside "cybersecurity" is found, after those who have the word.
        assert_eq!(
            names(&find(&db, "security", 10, None).unwrap()),
            ["Ivan Petrov", "Bob Stone", "Carl Cee"]
        );
    }
}
