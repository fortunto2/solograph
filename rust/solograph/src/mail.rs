//! What a mail search could see. The index is solomail's; a sync that stopped a week
//! ago used to answer "nothing found" the way an up-to-date one does.

use std::path::Path;

use anyhow::{Result, bail};
use chrono::{NaiveDateTime, TimeDelta};
use serde_json::{Value, json};

/// The sync runs several times a day: older than this it has stopped.
const STALE_HOURS: i64 = 24;

/// A note for the answer when the index of a searched mailbox is stale or half
/// imported, None when there is nothing to say. An unknown `account` is an error.
pub fn coverage(db: &Path, account: Option<&str>, now: NaiveDateTime) -> Result<Option<Value>> {
    let all = solomail::store::Store::open(db)?.stats()?;
    let names: Vec<&str> = all.iter().filter_map(|a| a["account"].as_str()).collect();
    if let Some(want) = account
        && !names.contains(&want)
    {
        bail!("no mailbox \"{want}\"; there are: {}", names.join(", "));
    }
    let behind: Vec<Value> = all
        .iter()
        .filter(|a| account.is_none_or(|w| a["account"] == w))
        .filter_map(|a| {
            let synced = a["synced_at"].as_str();
            let stale = synced
                .and_then(|s| NaiveDateTime::parse_from_str(s, "%Y-%m-%d %H:%M").ok())
                .is_none_or(|t| now - t > TimeDelta::hours(STALE_HOURS));
            let partial = a["full_import_done"] != true || a["pending"].as_i64().unwrap_or(0) > 0;
            (stale || partial).then(|| {
                json!({"account": a["account"], "synced_at": synced, "stale": stale,
                    "full_import_done": a["full_import_done"], "pending": a["pending"]})
            })
        })
        .collect();
    Ok((!behind.is_empty()).then(|| {
        json!({"coverage": {"status": "partial", "accounts": behind,
            "why": "the local mail index is behind Gmail here: a missing letter may exist"}})
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stale_half_imported_or_unknown_mailbox_is_said() {
        let t = tempfile::tempdir().unwrap();
        let db = t.path().join("mail.db");
        drop(solomail::store::Store::open(&db).unwrap());
        let now = chrono::Local::now();
        let c = rusqlite::Connection::open(&db).unwrap();
        for (name, full, age_h) in [("fresh", 1, 1), ("old", 1, 72), ("half", 0, 1)] {
            c.execute(
                "INSERT INTO accounts(account, full_done, synced_at) VALUES (?1, ?2, ?3)",
                rusqlite::params![name, full, now.timestamp() - age_h * 3600],
            )
            .unwrap();
        }
        let ask = |a| coverage(&db, a, now.naive_local());
        assert_eq!(ask(Some("fresh")).unwrap(), None);
        let old = ask(Some("old")).unwrap().unwrap();
        assert_eq!(old["coverage"]["accounts"][0]["stale"], true);
        let half = ask(Some("half")).unwrap().unwrap();
        assert_eq!(half["coverage"]["accounts"][0]["stale"], false);
        let all = ask(None).unwrap().unwrap();
        assert_eq!(all["coverage"]["accounts"].as_array().unwrap().len(), 2);
        let e = ask(Some("typo")).unwrap_err().to_string();
        assert!(e.contains("fresh"), "{e}");
    }
}
