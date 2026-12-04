//! Keeping the index in step with a mailbox, read-only.
//!
//! First a full import: take the mailbox's historyId, list every message id,
//! queue what the index lacks, fetch the queue. The queue is a table, so an
//! import cut off half-way resumes where it stopped. After that, incremental:
//! `history.list` from the stored historyId, applying adds, deletes and label
//! changes. Gmail keeps history for about a week; a 404 there means the cursor
//! expired, and the account is resynced: listed again, the gone dropped, the new
//! fetched, labels of the rest refreshed with a cheap `format=minimal` get.
//!
//! The cursor handling follows the reading of mxr's Gmail provider
//! (github.com/planetaryescape/mxr, crates/provider-gmail, MIT/Apache-2.0): keep
//! the largest historyId any page reports, and treat a 404 on history as an
//! expired cursor rather than an error. No code is copied from it.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Result, bail};
use rusqlite::TransactionBehavior;
use serde_json::Value;

use super::parse::{label_ids, message, num};
use super::store::{self, Store, excluded, queue, unqueue};

/// The read side of the Gmail API, as JSON in Gmail's own shapes. `None` is a
/// 404: a message deleted since it was listed, or a history cursor past retention.
pub trait Gmail: Sync {
    /// `users.getProfile`: emailAddress, historyId.
    fn profile(&self) -> Result<Value>;
    /// `users.labels.list`.
    fn labels(&self) -> Result<Value>;
    /// `users.messages.list`, one page.
    fn list(&self, page: Option<&str>) -> Result<Value>;
    /// `users.messages.get`, format=full (or minimal: ids and labels).
    fn get(&self, id: &str, minimal: bool) -> Result<Option<Value>>;
    /// `users.history.list` from `start`, one page.
    fn history(&self, start: u64, page: Option<&str>) -> Result<Option<Value>>;
}

#[derive(Debug, Clone)]
pub struct Options {
    pub workers: usize,
    /// Stop after this many fetches; the rest stays queued for the next run.
    pub limit: Option<usize>,
    pub progress: bool,
    /// At most this many message gets per second, all workers together: room
    /// left in a per-user quota the account's gws shares with this.
    pub rate: Option<f64>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            workers: 8,
            limit: None,
            progress: false,
            rate: None,
        }
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Report {
    /// "full", "incremental", or "resync" (the history cursor had expired).
    pub mode: &'static str,
    pub fetched: usize,
    pub relabeled: usize,
    pub deleted: usize,
    pub failed: usize,
    pub pending: i64,
    pub history_id: Option<u64>,
}

const BATCH: usize = 200;

// Write transactions are IMMEDIATE: take the write lock up front. A deferred transaction that reads
// and then writes gets SQLITE_BUSY at once, busy_timeout or not, when another
// process (a second `mail sync`) wrote in between.

pub fn sync(store: &mut Store, account: &str, api: &dyn Gmail, opt: &Options) -> Result<Report> {
    let st = store.state(account)?;
    let mut mode = "full";
    if st.full_done
        && let Some(start) = st.history_id
    {
        if let Some(r) = incremental(store, account, api, opt, start)? {
            return Ok(r);
        }
        mode = "resync";
        let reset = store::State {
            full_done: false,
            full_hid: None,
            history_id: None,
            ..st
        };
        store.set_state(account, &reset)?;
    }
    let mut r = full(store, account, api, opt)?;
    r.mode = mode;
    Ok(r)
}

fn full(store: &mut Store, account: &str, api: &dyn Gmail, opt: &Options) -> Result<Report> {
    let mut st = store.state(account)?;
    let mut r = Report::default();
    if st.full_hid.is_none() {
        // The cursor is read before listing: whatever changes while the list is
        // taken is replayed by history.list afterwards (adds are upserts).
        let profile = api.profile()?;
        let hid = num(&profile["historyId"]);
        if hid == 0 {
            bail!("Gmail profile has no historyId");
        }
        st.email = profile["emailAddress"]
            .as_str()
            .unwrap_or("")
            .to_lowercase();
        put_labels(store, account, api)?;
        let listed = list_all(api, opt.progress)?;
        let tx = store
            .db
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let local = {
            let mut s = tx.prepare("SELECT id FROM messages WHERE account = ?")?;
            s.query_map([account], |row| row.get::<_, String>(0))?
                .collect::<rusqlite::Result<HashSet<_>>>()?
        };
        for id in local.difference(&listed) {
            store::delete(&tx, account, id)?;
            r.deleted += 1;
        }
        for id in &listed {
            queue(&tx, account, id, local.contains(id))?;
        }
        tx.commit()?;
        st.full_hid = Some(hid);
        store.set_state(account, &st)?;
    }
    drain(store, account, api, opt, &mut r)?;
    r.pending = store.pending_count(account)?;
    if r.pending == 0 {
        st.history_id = st.full_hid.take();
        st.full_done = true;
    }
    store.set_state(account, &st)?;
    r.history_id = st.history_id;
    Ok(r)
}

fn put_labels(store: &Store, account: &str, api: &dyn Gmail) -> Result<()> {
    let v = api.labels()?;
    let labels: Vec<(String, String)> = v["labels"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|l| Some((l["id"].as_str()?.into(), l["name"].as_str()?.into())))
        .collect();
    store.put_labels(account, &labels)
}

fn list_all(api: &dyn Gmail, progress: bool) -> Result<HashSet<String>> {
    let mut ids = HashSet::new();
    let mut page: Option<String> = None;
    loop {
        let v = api.list(page.as_deref())?;
        for m in v["messages"].as_array().into_iter().flatten() {
            if let Some(id) = m["id"].as_str() {
                ids.insert(id.to_string());
            }
        }
        if progress {
            eprint!("\r  listed {} ids", ids.len());
        }
        match v["nextPageToken"].as_str() {
            Some(t) if !t.is_empty() => page = Some(t.to_string()),
            _ => break,
        }
    }
    if progress {
        eprintln!();
    }
    Ok(ids)
}

/// What one history.list run says changed.
#[derive(Default)]
struct Changes {
    added: HashSet<String>,
    deleted: HashSet<String>,
    labels: HashMap<String, Vec<String>>,
    latest: u64,
}

impl Changes {
    fn read(&mut self, page: &Value) {
        self.latest = self.latest.max(num(&page["historyId"]));
        for rec in page["history"].as_array().into_iter().flatten() {
            for a in rec["messagesAdded"].as_array().into_iter().flatten() {
                let m = &a["message"];
                if let Some(id) = m["id"].as_str() {
                    self.deleted.remove(id);
                    if excluded(&label_ids(&m["labelIds"])) {
                        self.added.remove(id);
                    } else {
                        self.added.insert(id.to_string());
                    }
                }
            }
            for d in rec["messagesDeleted"].as_array().into_iter().flatten() {
                if let Some(id) = d["message"]["id"].as_str() {
                    self.added.remove(id);
                    self.labels.remove(id);
                    self.deleted.insert(id.to_string());
                }
            }
            for key in ["labelsAdded", "labelsRemoved"] {
                for c in rec[key].as_array().into_iter().flatten() {
                    // The record carries the message's whole label set after the change.
                    let m = &c["message"];
                    if let Some(id) = m["id"].as_str() {
                        self.labels
                            .insert(id.to_string(), label_ids(&m["labelIds"]));
                    }
                }
            }
        }
    }
}

/// None when the cursor has expired (history.list answered 404).
fn incremental(
    store: &mut Store,
    account: &str,
    api: &dyn Gmail,
    opt: &Options,
    start: u64,
) -> Result<Option<Report>> {
    let mut ch = Changes {
        latest: start,
        ..Default::default()
    };
    let mut page: Option<String> = None;
    loop {
        let Some(v) = api.history(start, page.as_deref())? else {
            return Ok(None);
        };
        ch.read(&v);
        match v["nextPageToken"].as_str() {
            Some(t) if !t.is_empty() => page = Some(t.to_string()),
            _ => break,
        }
    }
    let mut r = Report {
        mode: "incremental",
        ..Default::default()
    };
    let tx = store
        .db
        .transaction_with_behavior(TransactionBehavior::Immediate)?;
    for id in &ch.deleted {
        unqueue(&tx, account, id)?;
        r.deleted += store::delete(&tx, account, id)? as usize;
    }
    for (id, labels) in &ch.labels {
        if ch.added.contains(id) || ch.deleted.contains(id) {
            continue;
        }
        if excluded(labels) {
            r.deleted += store::delete(&tx, account, id)? as usize;
        } else if store::set_labels(&tx, account, id, labels)? {
            r.relabeled += 1;
        } else {
            // Out of spam or trash: the index never had it.
            queue(&tx, account, id, false)?;
        }
    }
    for id in &ch.added {
        queue(&tx, account, id, false)?;
    }
    tx.commit()?;
    drain(store, account, api, opt, &mut r)?;
    r.pending = store.pending_count(account)?;
    let mut st = store.state(account)?;
    // The cursor moves only once the queue is empty: a run cut short replays
    // the same history next time, and every step of it is idempotent.
    if r.pending == 0 {
        st.history_id = Some(ch.latest);
    }
    store.set_state(account, &st)?;
    r.history_id = st.history_id;
    Ok(Some(r))
}

type Fetched = (String, bool, Result<Option<Value>>);

/// Fetch the queue `opt.workers` at a time, writing each batch in one transaction.
fn drain(
    store: &mut Store,
    account: &str,
    api: &dyn Gmail,
    opt: &Options,
    r: &mut Report,
) -> Result<()> {
    let total = store.pending_count(account)?;
    let mut done = 0usize;
    loop {
        let room = opt
            .limit
            .map_or(BATCH, |l| l.saturating_sub(done).min(BATCH));
        if room == 0 {
            return Ok(());
        }
        let batch = store.pending_batch(account, room)?;
        if batch.is_empty() {
            return Ok(());
        }
        let got = fetch(api, &batch, opt.workers.max(1), opt.rate);
        let tx = store
            .db
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut first_err = None;
        let mut ok = 0;
        for (id, labels_only, res) in got {
            match res {
                Ok(Some(v)) => {
                    let labels = label_ids(&v["labelIds"]);
                    if excluded(&labels) {
                        r.deleted += store::delete(&tx, account, &id)? as usize;
                    } else if labels_only {
                        store::set_labels(&tx, account, &id, &labels)?;
                        r.relabeled += 1;
                    } else {
                        store::upsert(&tx, account, &message(&v))?;
                        r.fetched += 1;
                    }
                }
                Ok(None) => r.deleted += store::delete(&tx, account, &id)? as usize,
                Err(e) => {
                    r.failed += 1;
                    first_err.get_or_insert(e);
                    continue;
                }
            }
            unqueue(&tx, account, &id)?;
            ok += 1;
        }
        tx.commit()?;
        done += batch.len();
        if let Some(e) = first_err
            && ok == 0
        {
            // A whole batch failing is not a flaky message: stop, keep the queue.
            return Err(e.context(format!("{account}: every fetch in a batch failed")));
        }
        if opt.progress {
            eprint!("\r  {account}: {done}/{total} fetched");
            if done as i64 >= total {
                eprintln!();
            }
        }
    }
}

fn fetch(
    api: &dyn Gmail,
    batch: &[(String, bool)],
    workers: usize,
    rate: Option<f64>,
) -> Vec<Fetched> {
    let next = AtomicUsize::new(0);
    // Each get takes the next free slot `gap` apart, shared by all workers.
    let gap = rate
        .filter(|r| *r > 0.0)
        .map(|r| std::time::Duration::from_secs_f64(1.0 / r));
    let slot = std::sync::Mutex::new(std::time::Instant::now());
    let pace = || {
        if let Some(gap) = gap {
            let at = {
                let mut s = slot.lock().unwrap_or_else(|e| e.into_inner());
                let at = (*s).max(std::time::Instant::now());
                *s = at + gap;
                at
            };
            std::thread::sleep(at.saturating_duration_since(std::time::Instant::now()));
        }
    };
    let mut out: Vec<Fetched> = Vec::with_capacity(batch.len());
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..workers.min(batch.len()))
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some((id, labels_only)) = batch.get(i) else {
                            return mine;
                        };
                        pace();
                        mine.push((id.clone(), *labels_only, api.get(id, *labels_only)));
                    }
                })
            })
            .collect();
        for h in handles {
            out.extend(h.join().unwrap_or_default());
        }
    });
    out
}
