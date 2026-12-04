//! A local, read-only index of Gmail boxes: searched offline in milliseconds,
//! kept current by `solograph mail sync`. Nothing here sends, labels, archives or
//! deletes mail; the ids it prints are for a tool that does (`gws gmail
//! users messages batchModify`).

pub mod cli;
pub mod google;
pub mod parse;
pub mod search;
pub mod store;
pub mod sync;
#[cfg(test)]
mod tests;

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde_json::Value;

use crate::paths::{env_path, expand, home};

/// One mailbox: a short name, the gws config dir whose OAuth client it uses,
/// and the address it must sign in as, when known.
#[derive(Debug, Clone)]
pub struct Account {
    pub name: String,
    pub gws_dir: PathBuf,
    pub email: Option<String>,
    /// A Gmail search limiting what the full import lists (e.g. `newer_than:3y`);
    /// new mail arrives through history whatever it says.
    pub query: Option<String>,
    /// Message gets per second at most (`rate = 2.5`): leaves room in a small
    /// per-user quota for gws, which shares the OAuth client's project.
    pub rate: Option<f64>,
}

pub fn db_path() -> PathBuf {
    env_path("SOLOGRAPH_MAIL_DB")
        .unwrap_or_else(|| home().join(".solo").join("mail").join("mail.db"))
}

fn config_path() -> PathBuf {
    env_path("SOLOGRAPH_MAIL_ACCOUNTS")
        .unwrap_or_else(|| home().join(".solo").join("mail").join("accounts.toml"))
}

/// The accounts in `~/.solo/mail/accounts.toml`:
///
/// ```toml
/// [accounts.work]
/// gws = "~/.config/gws-work"     # its client_secret.json is the OAuth client
/// email = "me@example.com"       # optional: the login must be this address
/// query = "newer_than:3y"        # optional: what the full import lists
/// rate = 2.5                     # optional: message gets per second at most
/// ```
///
/// Without the file: every `~/.config/gws-<name>/` holding a client_secret.json.
pub fn accounts() -> Result<Vec<Account>> {
    let path = config_path();
    if path.exists() {
        return parse_accounts(&std::fs::read_to_string(&path)?)
            .with_context(|| format!("reading {}", path.display()));
    }
    let mut out = Vec::new();
    for e in std::fs::read_dir(home().join(".config"))
        .into_iter()
        .flatten()
        .flatten()
    {
        let name = e.file_name().to_string_lossy().into_owned();
        if let Some(short) = name.strip_prefix("gws-")
            && e.path().join("client_secret.json").exists()
        {
            out.push(Account {
                name: short.to_string(),
                gws_dir: e.path(),
                email: None,
                query: None,
                rate: None,
            });
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

pub fn parse_accounts(raw: &str) -> Result<Vec<Account>> {
    let v: toml::Value = toml::from_str(raw)?;
    let Some(table) = v.get("accounts").and_then(toml::Value::as_table) else {
        bail!("no [accounts.<name>] tables");
    };
    let mut out = Vec::new();
    for (name, a) in table {
        let gws = a
            .get("gws")
            .and_then(toml::Value::as_str)
            .with_context(|| format!("account {name} has no `gws` dir"))?;
        out.push(Account {
            name: name.clone(),
            gws_dir: expand(gws),
            email: a
                .get("email")
                .and_then(toml::Value::as_str)
                .map(str::to_lowercase),
            query: a
                .get("query")
                .and_then(toml::Value::as_str)
                .map(String::from),
            rate: a
                .get("rate")
                .and_then(|r| r.as_float().or(r.as_integer().map(|i| i as f64))),
        });
    }
    Ok(out)
}

/// The named account, or every account when `name` is None.
pub fn pick(name: Option<&str>) -> Result<Vec<Account>> {
    let all = accounts()?;
    if all.is_empty() {
        bail!(
            "no mail accounts: write {} (see `solograph mail --help`)",
            config_path().display()
        );
    }
    match name {
        None => Ok(all),
        Some(n) => {
            let names: Vec<&str> = all.iter().map(|a| a.name.as_str()).collect();
            let found = all.iter().find(|a| a.name == n).cloned();
            found
                .map(|a| vec![a])
                .with_context(|| format!("no account {n}; configured: {}", names.join(", ")))
        }
    }
}

/// Search the index. `query` may carry Gmail operators (see search.rs).
pub fn search_at(path: &Path, query: &str, account: Option<&str>, n: usize) -> Result<Vec<Value>> {
    let st = store::Store::open(path)?;
    let q = search::Query::parse(query, account, chrono::Utc::now().timestamp_millis())?;
    q.run(&st.db, n)
}
