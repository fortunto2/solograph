//! The user's product numbers: `~/.solo/metrics/metrics.db`, written hourly by
//! `solopreneur/harness/analytics-loop/metrics_db.py` (loop snapshots, hypotheses, yt_watch
//! readings), read here and nowhere written. Design: superduper-analytics `docs/metrics-db.md`.

use std::path::{Path, PathBuf};

use anyhow::Result;
use rusqlite::{Connection, OpenFlags, params};
use serde_json::{Value, json};

use crate::paths::{env_path, home};

/// SOLOGRAPH_METRICS_DB, else the collector's default.
pub fn db_path() -> PathBuf {
    env_path("SOLOGRAPH_METRICS_DB").unwrap_or_else(|| home().join(".solo/metrics/metrics.db"))
}

fn open(path: &Path) -> Result<Connection> {
    Ok(Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?)
}

/// When each source was last read: every answer carries it, so a stale source looks stale, not quiet.
fn freshness(db: &Connection) -> Result<Value> {
    let mut st = db.prepare("SELECT source, at, rows FROM ingests ORDER BY source")?;
    let rows = st.query_map([], |r| {
        Ok(json!({"source": r.get::<_, String>(0)?, "read_at": r.get::<_, String>(1)?, "rows": r.get::<_, i64>(2)?}))
    })?;
    Ok(Value::Array(rows.collect::<rusqlite::Result<_>>()?))
}

fn pct(first: f64, last: f64) -> Value {
    if first == 0.0 {
        Value::Null
    } else {
        json!(((last - first) / first.abs() * 1000.0).round() / 10.0)
    }
}

/// Series for keys matching `metric_like` (SQL LIKE) and/or one product, over the last `days`
/// snapshot days: first, last, delta, delta %, and the points.
pub fn query(
    path: &Path,
    product: Option<&str>,
    metric_like: Option<&str>,
    days: usize,
) -> Result<Value> {
    let db = open(path)?;
    let mut st = db.prepare(
        "SELECT metric, day, value FROM metrics
         WHERE (?1 IS NULL OR product = ?1) AND (?2 IS NULL OR metric LIKE ?2)
           AND day >= date((SELECT max(day) FROM metrics), '-' || ?3 || ' days')
         ORDER BY metric, day",
    )?;
    let rows = st.query_map(params![product, metric_like, days as i64 - 1], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, String>(1)?,
            r.get::<_, Option<f64>>(2)?,
        ))
    })?;
    let mut out: Vec<Value> = Vec::new();
    let mut cur: Option<(String, Vec<(String, f64)>)> = None;
    let flush = |out: &mut Vec<Value>, k: String, pts: Vec<(String, f64)>| {
        let (first, last) = (pts[0].1, pts[pts.len() - 1].1);
        out.push(json!({"metric": k, "first": first, "last": last, "delta": last - first,
            "delta_pct": pct(first, last), "points": pts.iter().map(|(d, v)| json!([d, v])).collect::<Vec<_>>()}));
    };
    for row in rows {
        let (k, d, v) = row?;
        let Some(v) = v else { continue };
        match &mut cur {
            Some((ck, pts)) if *ck == k => pts.push((d, v)),
            _ => {
                if let Some((ck, pts)) = cur.take() {
                    flush(&mut out, ck, pts);
                }
                cur = Some((k, vec![(d, v)]));
            }
        }
    }
    if let Some((ck, pts)) = cur {
        flush(&mut out, ck, pts);
    }
    let n = out.len();
    out.truncate(200);
    Ok(
        json!({"series": out, "matched": n, "shown": n.min(200), "sources": freshness(&db)?,
        "note": "never sum families: traffic.* is sampled and people_* counts people-days; store.* is Apple's exact totals"}),
    )
}

/// Keys whose latest value moved past both thresholds against the mean of the `baseline_days`
/// before it. Numerators/denominators and one-day keys are skipped.
pub fn digest(
    path: &Path,
    baseline_days: usize,
    min_pct: f64,
    min_abs: f64,
    product: Option<&str>,
) -> Result<Value> {
    let db = open(path)?;
    let mut st = db.prepare(
        "WITH last AS (SELECT max(day) d FROM metrics),
         now AS (SELECT metric, value FROM metrics, last WHERE day = last.d),
         base AS (SELECT metric, avg(value) v, count(*) n FROM metrics, last
                  WHERE day < last.d AND day >= date(last.d, '-' || ?1 || ' days') GROUP BY metric)
         SELECT now.metric, base.v, now.value, (SELECT d FROM last) FROM now JOIN base USING(metric)
         JOIN metrics m ON m.metric = now.metric AND m.day = (SELECT d FROM last)
         WHERE now.metric NOT LIKE '%\\_num' ESCAPE '\\' AND now.metric NOT LIKE '%\\_den' ESCAPE '\\'
           AND (?2 IS NULL OR m.product = ?2)",
    )?;
    let rows = st.query_map(params![baseline_days as i64, product], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, f64>(1)?,
            r.get::<_, f64>(2)?,
            r.get::<_, String>(3)?,
        ))
    })?;
    let mut moved = Vec::new();
    let mut day = String::new();
    for row in rows {
        let (k, base, now, d) = row?;
        day = d;
        let delta = now - base;
        let rel = if base == 0.0 {
            f64::INFINITY
        } else {
            delta.abs() / base.abs()
        };
        if delta.abs() >= min_abs && rel >= min_pct {
            moved.push((
                rel.min(1e9),
                json!({"metric": k, "baseline_mean": (base * 100.0).round() / 100.0,
                "now": now, "delta": (delta * 100.0).round() / 100.0, "delta_pct": pct(base, now)}),
            ));
        }
    }
    moved.sort_by(|a, b| b.0.total_cmp(&a.0));
    Ok(
        json!({"day": day, "baseline_days": baseline_days, "moved": moved.into_iter().map(|m| m.1).take(60).collect::<Vec<_>>(),
        "sources": freshness(&db)?}),
    )
}

/// Hypotheses with the current value of their metric against the baseline.
/// `status`: open, due (open with deadline ≤ the latest day), or all.
pub fn hypotheses(path: &Path, status: &str, product: Option<&str>) -> Result<Value> {
    let db = open(path)?;
    let mut st = db.prepare(
        "SELECT h.id, h.product, h.metric, h.direction, h.baseline, h.deadline, h.claim, h.status, h.closed, h.result,
                (SELECT value FROM metrics m WHERE m.metric = h.metric ORDER BY day DESC LIMIT 1),
                (SELECT max(day) FROM metrics)
         FROM hypotheses h
         WHERE (?1 = 'all' OR h.status = 'open') AND (?2 IS NULL OR h.product = ?2)
           AND (?1 != 'due' OR h.deadline <= (SELECT max(day) FROM metrics))
         ORDER BY h.deadline",
    )?;
    let rows = st.query_map(params![status, product], |r| {
        Ok(
            json!({"id": r.get::<_, Option<String>>(0)?, "product": r.get::<_, Option<String>>(1)?,
            "metric": r.get::<_, Option<String>>(2)?, "direction": r.get::<_, Option<String>>(3)?,
            "baseline": r.get::<_, Option<f64>>(4)?, "deadline": r.get::<_, Option<String>>(5)?,
            "claim": r.get::<_, Option<String>>(6)?, "status": r.get::<_, Option<String>>(7)?,
            "closed": r.get::<_, Option<String>>(8)?, "closed_value": r.get::<_, Option<f64>>(9)?,
            "current": r.get::<_, Option<f64>>(10)?, "as_of": r.get::<_, Option<String>>(11)?}),
        )
    })?;
    Ok(
        json!({"hypotheses": rows.collect::<rusqlite::Result<Vec<_>>>()?, "sources": freshness(&db)?}),
    )
}

/// The latest reading of every video published in the last `days`, views/hour between its last
/// two readings, and yt_watch's verdict for a short at 24 h: HIT ≥1000, ok ≥300, flat.
pub fn youtube_fresh(path: &Path, days: usize) -> Result<Value> {
    let db = open(path)?;
    let mut st = db.prepare(
        "WITH r AS (SELECT *, row_number() OVER (PARTITION BY video_id ORDER BY at DESC) k FROM yt_readings)
         SELECT a.video_id, a.channel, a.title, a.short, a.age_h, a.views, a.likes, a.comments, a.at, b.views, b.age_h
         FROM r a LEFT JOIN r b ON b.video_id = a.video_id AND b.k = 2
         WHERE a.k = 1 AND a.age_h <= ?1 * 24 ORDER BY a.short DESC, a.views DESC",
    )?;
    let rows = st.query_map(params![days as i64], |r| {
        let (short, age, views): (bool, f64, i64) = (r.get(3)?, r.get(4)?, r.get(5)?);
        let prev: (Option<i64>, Option<f64>) = (r.get(9)?, r.get(10)?);
        let per_hour = match prev {
            (Some(v), Some(h)) if age - h >= 0.5 => Some((views - v) as f64 / (age - h)),
            _ if age > 0.5 => Some(views as f64 / age),
            _ => None,
        };
        let verdict = if !short { "long" } else if age < 24.0 { "early" } else if views >= 1000 { "HIT" } else if views >= 300 { "ok" } else { "flat" };
        Ok(json!({"id": r.get::<_, String>(0)?, "channel": r.get::<_, Option<String>>(1)?,
            "title": r.get::<_, Option<String>>(2)?, "verdict": verdict, "views": views,
            "views_per_hour": per_hour.map(|x| x.round()), "age_h": age, "likes": r.get::<_, Option<i64>>(6)?,
            "comments": r.get::<_, Option<i64>>(7)?, "read_at": r.get::<_, String>(8)?}))
    })?;
    Ok(json!({"videos": rows.collect::<rusqlite::Result<Vec<_>>>()?, "sources": freshness(&db)?}))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(dir: &Path) -> PathBuf {
        let p = dir.join("metrics.db");
        if p.exists() {
            return p;
        }
        let db = Connection::open(&p).unwrap();
        db.execute_batch(
            "CREATE TABLE metrics (metric TEXT, product TEXT, family TEXT, day TEXT, value REAL, source TEXT);
             CREATE TABLE hypotheses (id TEXT, opened TEXT, product TEXT, metric TEXT, direction TEXT, baseline REAL,
               deadline TEXT, claim TEXT, min_pct REAL, min_abs REAL, status TEXT, closed TEXT, result REAL, raw TEXT);
             CREATE TABLE yt_readings (video_id TEXT, at TEXT, channel TEXT, title TEXT, short INTEGER, age_h REAL,
               views INTEGER, likes INTEGER, comments INTEGER);
             CREATE TABLE ingests (source TEXT, at TEXT, rows INTEGER, note TEXT);
             INSERT INTO ingests VALUES ('loop', '2026-12-06T10:00:00+00:00', 9, NULL);
             INSERT INTO metrics VALUES
               ('search.l2f.clicks_7d','l2f','search','2026-12-01',60,'loop'),
               ('search.l2f.clicks_7d','l2f','search','2026-12-02',62,'loop'),
               ('search.l2f.clicks_7d','l2f','search','2026-12-03',100,'loop'),
               ('retention.l2f.ios.d1_num','l2f','retention','2026-12-01',1,'loop'),
               ('retention.l2f.ios.d1_num','l2f','retention','2026-12-03',9,'loop'),
               ('traffic.sd.web.pv_1d','sd','traffic','2026-12-02',50,'loop'),
               ('traffic.sd.web.pv_1d','sd','traffic','2026-12-03',51,'loop');
             INSERT INTO hypotheses VALUES ('h1','2026-11-27','l2f','search.l2f.clicks_7d','up',63,'2026-12-03','x',0.15,8,'open',NULL,NULL,'{}'),
               ('h2','2026-11-27','l2f','search.l2f.clicks_7d','up',63,'2026-12-09','y',0.15,8,'open',NULL,NULL,'{}'),
               ('h3','2026-11-27','sd','traffic.sd.web.pv_1d','up',1,'2026-12-01','z',0.15,8,'wrong','2026-12-01',0,'{}');
             INSERT INTO yt_readings VALUES ('a','2026-12-06T10:00','@c','t',1,24,1200,1,0),('a','2026-12-06T08:00','@c','t',1,22,1000,1,0),
               ('b','2026-12-06T10:00','@c','u',1,30,100,0,0),('c','2026-12-06T10:00','@c','long one',0,5,10,0,0),
               ('old','2026-12-06T10:00','@c','v',1,200,5000,0,0);",
        )
        .unwrap();
        p
    }

    #[test]
    fn query_gives_first_last_and_delta_per_key() {
        let t = tempfile::tempdir().unwrap();
        let v = query(&fixture(t.path()), Some("l2f"), Some("search.%"), 3).unwrap();
        let s = &v["series"][0];
        assert_eq!(s["metric"], "search.l2f.clicks_7d");
        assert_eq!(
            (s["first"].as_f64(), s["last"].as_f64(), s["delta"].as_f64()),
            (Some(60.0), Some(100.0), Some(40.0))
        );
        assert_eq!(s["delta_pct"].as_f64(), Some(66.7));
        assert_eq!(v["sources"][0]["source"], "loop");
        // a two-day window drops the first point
        let v = query(&fixture(t.path()), None, Some("search.%"), 2).unwrap();
        assert_eq!(v["series"][0]["first"].as_f64(), Some(62.0));
    }

    #[test]
    fn digest_keeps_real_moves_and_skips_numerators_and_noise() {
        let t = tempfile::tempdir().unwrap();
        let v = digest(&fixture(t.path()), 7, 0.3, 2.0, None).unwrap();
        let moved: Vec<_> = v["moved"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["metric"].as_str().unwrap())
            .collect();
        assert_eq!(
            moved,
            ["search.l2f.clicks_7d"],
            "pv 50→51 is noise, d1_num is a numerator"
        );
        assert_eq!(v["day"], "2026-12-03");
    }

    #[test]
    fn hypotheses_carry_current_value_and_due_filters_by_deadline() {
        let t = tempfile::tempdir().unwrap();
        let p = fixture(t.path());
        let open = hypotheses(&p, "open", None).unwrap();
        assert_eq!(open["hypotheses"].as_array().unwrap().len(), 2);
        assert_eq!(open["hypotheses"][0]["current"].as_f64(), Some(100.0));
        let due = hypotheses(&p, "due", None).unwrap();
        assert_eq!(due["hypotheses"].as_array().unwrap().len(), 1);
        assert_eq!(due["hypotheses"][0]["id"], "h1");
        assert_eq!(
            hypotheses(&p, "all", None).unwrap()["hypotheses"]
                .as_array()
                .unwrap()
                .len(),
            3
        );
    }

    #[test]
    fn youtube_fresh_judges_shorts_at_24h_and_measures_speed() {
        let t = tempfile::tempdir().unwrap();
        let v = youtube_fresh(&fixture(t.path()), 4).unwrap();
        let vids = v["videos"].as_array().unwrap();
        let by = |id: &str| vids.iter().find(|x| x["id"] == id).cloned();
        assert_eq!(by("a").unwrap()["verdict"], "HIT");
        assert_eq!(by("a").unwrap()["views_per_hour"].as_f64(), Some(100.0));
        assert_eq!(by("b").unwrap()["verdict"], "flat");
        assert_eq!(by("c").unwrap()["verdict"], "long");
        assert!(by("old").is_none(), "older than the window");
    }
}
