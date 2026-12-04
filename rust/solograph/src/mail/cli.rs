//! `solograph mail …`: login, sync, search, thread, people, status.

use anyhow::{Result, bail};
use serde_json::{Value, json};

use super::google::{self, Google};
use super::store::Store;
use super::sync::{self, Options};
use crate::cli::Args;

pub const USAGE: &str = "solograph mail — a local, read-only index of Gmail boxes

  solograph mail login --account A|all [--from-gws]   browser consent for A
                                          (gmail.readonly), token into the Keychain; once per
                                          account. --from-gws takes the token gws already has
                                          instead, access narrowed to gmail.readonly, or to
                                          gmail.modify alone if that is all it was granted
  solograph mail sync [--account A] [-n N] [--workers N] [--rate R]   full import first
                                          (resumable; -n caps fetches per run), then
                                          incremental from Gmail's history
  solograph mail search QUERY [--account A] [-n N]   words plus Gmail operators: from:
                                          to: label: in: is: has:attachment after:
                                          before: newer_than: older_than: account:
  solograph mail thread ID [--account A]  a thread (by thread id or any message id), bodies
  solograph mail people [FILTER] [--account A] [-n N]   who wrote, who got mail from you,
                                          threads where both wrote
  solograph mail status                   accounts, counts, cursors
  Every command takes --json. Ids printed are Gmail message ids: hand them to
  `gws gmail users messages batchModify` to act on them. This never writes to a mailbox.

Accounts: ~/.solo/mail/accounts.toml (SOLOGRAPH_MAIL_ACCOUNTS), one table per box:
  [accounts.work]
  gws = \"~/.config/gws-work\"   # the gws config dir whose client_secret.json to use
  email = \"me@example.com\"     # optional: login must be this address
  query = \"newer_than:3y\"      # optional: limits what the full import lists
  rate = 2.5                   # optional: gets/s at most, room for gws in a small quota
Without it, every ~/.config/gws-<name>/ with a client_secret.json is account <name>.
Index: ~/.solo/mail/mail.db (SOLOGRAPH_MAIL_DB).";

fn pretty(v: &Value) -> String {
    serde_json::to_string_pretty(v).unwrap_or_else(|_| v.to_string())
}

fn s<'a>(v: &'a Value, k: &str) -> &'a str {
    v.get(k).and_then(Value::as_str).unwrap_or("")
}

pub fn run(raw: &[String]) -> Result<()> {
    let Some(sub) = raw.first() else {
        println!("{USAGE}");
        return Ok(());
    };
    let a = Args::parse(&raw[1..])?;
    match sub.as_str() {
        "login" => login(&a),
        "sync" => sync_cmd(&a),
        "search" => search(&a),
        "thread" => thread(&a),
        "people" => people(&a),
        "status" => status(&a),
        "-h" | "--help" | "help" => {
            println!("{USAGE}");
            Ok(())
        }
        other => bail!("unknown mail command: {other}\n\n{USAGE}"),
    }
}

fn login(a: &Args) -> Result<()> {
    let Some(name) = a.val("account") else {
        bail!("login needs --account NAME (one browser consent per account)");
    };
    for acct in super::pick((name != "all").then_some(name))? {
        let email = if a.on("from-gws") {
            google::login_from_gws(&acct)?
        } else {
            google::login(&acct)?
        };
        println!("{}: {email}, token in the Keychain", acct.name);
    }
    Ok(())
}

fn sync_cmd(a: &Args) -> Result<()> {
    let base = Options {
        workers: a.num("workers", 8)?,
        limit: a.val("limit").map(str::parse).transpose()?,
        progress: !a.on("json"),
        rate: a.val("rate").map(str::parse).transpose()?,
    };
    let mut store = Store::open(&super::db_path())?;
    let (mut reports, mut failed) = (Vec::new(), Vec::new());
    for acct in super::pick(a.val("account"))? {
        let api = match Google::connect(&acct) {
            Ok(api) => api,
            Err(e) => {
                eprintln!("{}: {e:#}", acct.name);
                failed.push(acct.name.clone());
                continue;
            }
        };
        let opt = Options {
            rate: base.rate.or(acct.rate),
            ..base.clone()
        };
        let t = std::time::Instant::now();
        match sync::sync(&mut store, &acct.name, &api, &opt) {
            Ok(r) => {
                if !a.on("json") {
                    println!(
                        "{}: {} — {} fetched, {} relabeled, {} deleted, {} failed, {} queued ({:.1}s)",
                        acct.name,
                        r.mode,
                        r.fetched,
                        r.relabeled,
                        r.deleted,
                        r.failed,
                        r.pending,
                        t.elapsed().as_secs_f64()
                    );
                }
                reports.push(
                    json!({"account": acct.name, "mode": r.mode, "fetched": r.fetched,
                    "relabeled": r.relabeled, "deleted": r.deleted, "failed": r.failed,
                    "pending": r.pending, "history_id": r.history_id}),
                );
            }
            Err(e) => {
                eprintln!("{}: sync failed: {e:#}", acct.name);
                failed.push(acct.name.clone());
            }
        }
    }
    if a.on("json") {
        println!("{}", pretty(&json!({"synced": reports, "failed": failed})));
    }
    if !failed.is_empty() {
        bail!(
            "{} account(s) not synced: {}",
            failed.len(),
            failed.join(", ")
        );
    }
    Ok(())
}

fn search(a: &Args) -> Result<()> {
    let hits = super::search_at(
        &super::db_path(),
        &a.words(0, "query")?,
        a.val("account"),
        a.num("limit", 10)?,
    )?;
    if a.on("json") {
        println!("{}", pretty(&Value::Array(hits)));
        return Ok(());
    }
    if hits.is_empty() {
        println!("No messages found.");
    }
    for h in &hits {
        println!(
            "{}  {:4} {}  {}\n    {}\n    from {}  [{}]\n    {}",
            s(h, "date"),
            s(h, "account"),
            s(h, "id"),
            s(h, "thread_id"),
            s(h, "subject"),
            s(h, "from"),
            h["labels"].as_array().map_or(String::new(), |l| {
                l.iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join(" ")
            }),
            s(h, "snippet").replace('\n', " ")
        );
    }
    Ok(())
}

fn thread(a: &Args) -> Result<()> {
    let store = Store::open(&super::db_path())?;
    let t = store.thread(a.arg(0, "thread or message id")?, a.val("account"))?;
    if a.on("json") {
        println!("{}", pretty(&t));
        return Ok(());
    }
    println!("{}  thread {}", s(&t, "account"), s(&t, "thread_id"));
    for m in t["messages"].as_array().into_iter().flatten() {
        println!(
            "\n── {}  {}\nFrom: {}\nTo: {}\nSubject: {}\n\n{}",
            s(m, "date"),
            s(m, "id"),
            s(m, "from"),
            s(m, "to"),
            s(m, "subject"),
            s(m, "body")
        );
    }
    Ok(())
}

fn people(a: &Args) -> Result<()> {
    let store = Store::open(&super::db_path())?;
    let filter = (!a.pos.is_empty()).then(|| a.pos.join(" "));
    let rows = store.people(a.val("account"), filter.as_deref(), a.num("limit", 30)?)?;
    if a.on("json") {
        println!("{}", pretty(&Value::Array(rows)));
        return Ok(());
    }
    println!("{:>5} {:>5} {:>5}  {:16}  who", "both", "in", "out", "last");
    for r in &rows {
        let name = s(r, "name");
        let who = if name.is_empty() {
            s(r, "email").to_string()
        } else {
            format!("{name} <{}>", s(r, "email"))
        };
        println!(
            "{:>5} {:>5} {:>5}  {:16}  {who}",
            r["two_way_threads"].as_i64().unwrap_or(0),
            r["wrote"].as_i64().unwrap_or(0),
            r["got"].as_i64().unwrap_or(0),
            s(r, "last")
        );
    }
    Ok(())
}

fn status(a: &Args) -> Result<()> {
    let store = Store::open(&super::db_path())?;
    let indexed = store.stats()?;
    let mut rows = Vec::new();
    for acct in super::accounts()? {
        let token = google::keychain_get(&acct.name)?.is_some();
        let idx = indexed
            .iter()
            .find(|r| r["account"] == acct.name.as_str())
            .cloned()
            .unwrap_or(json!({}));
        rows.push(json!({"account": acct.name, "gws": acct.gws_dir, "token": token, "index": idx}));
    }
    if a.on("json") {
        println!("{}", pretty(&Value::Array(rows)));
        return Ok(());
    }
    for r in &rows {
        let i = &r["index"];
        println!(
            "{:6} token:{:3}  {:28} {:>7} msgs  queued {}  synced {}",
            s(r, "account"),
            if r["token"] == true { "yes" } else { "no" },
            s(i, "email"),
            i["messages"].as_i64().unwrap_or(0),
            i["pending"].as_i64().unwrap_or(0),
            s(i, "synced_at")
        );
    }
    Ok(())
}
