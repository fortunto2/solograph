//! The real Gmail API, read-only: OAuth with the `gmail.readonly` scope and
//! nothing else, the refresh token in the macOS Keychain, the access token only
//! in memory. The OAuth client is the one gws already uses (its
//! `client_secret.json`, read where it lies, never copied). Every write to a
//! mailbox stays in gws.

use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde_json::Value;

use super::Account;
use super::sync::Gmail;

pub const SCOPE: &str = "https://www.googleapis.com/auth/gmail.readonly";
/// The fallback for a token imported from gws, whose grant has gmail.modify
/// but not gmail.readonly: Google narrows only to scopes granted verbatim.
/// Still no Drive, Calendar or anything else, and this module only ever GETs.
const MODIFY: &str = "https://www.googleapis.com/auth/gmail.modify";
const API: &str = "https://gmail.googleapis.com/gmail/v1/users/me";
const KEYCHAIN_SERVICE: &str = "solograph-mail";

/// The installed-app OAuth client from gws's config dir.
pub struct Client {
    id: String,
    secret: String,
    auth_uri: String,
    token_uri: String,
}

impl Client {
    pub fn load(acct: &Account) -> Result<Self> {
        let path = acct.gws_dir.join("client_secret.json");
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("no OAuth client at {}", path.display()))?;
        let v: Value = serde_json::from_str(&raw)?;
        let c = v.get("installed").or_else(|| v.get("web")).unwrap_or(&v);
        let field = |k: &str| c[k].as_str().unwrap_or("").to_string();
        let client = Self {
            id: field("client_id"),
            secret: field("client_secret"),
            auth_uri: Some(field("auth_uri"))
                .filter(|u| !u.is_empty())
                .unwrap_or_else(|| "https://accounts.google.com/o/oauth2/auth".into()),
            token_uri: Some(field("token_uri"))
                .filter(|u| !u.is_empty())
                .unwrap_or_else(|| "https://oauth2.googleapis.com/token".into()),
        };
        if client.id.is_empty() || client.secret.is_empty() {
            bail!("{} has no client_id/client_secret", path.display());
        }
        Ok(client)
    }
}

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(60)))
        .http_status_as_error(false)
        .build()
        .into()
}

// ---- Keychain, through /usr/bin/security --------------------------------------

/// The stored refresh token, None when there is none.
pub fn keychain_get(account: &str) -> Result<Option<String>> {
    let out = Command::new("security")
        .args([
            "find-generic-password",
            "-s",
            KEYCHAIN_SERVICE,
            "-a",
            account,
            "-w",
        ])
        .stderr(Stdio::null())
        .output()
        .context("running security(1)")?;
    if !out.status.success() {
        return Ok(None);
    }
    Ok(Some(String::from_utf8_lossy(&out.stdout).trim().to_string()).filter(|t| !t.is_empty()))
}

/// Store a refresh token. It goes through `security -i` on stdin, so it never
/// appears in a process list the way an argv value would.
pub fn keychain_set(account: &str, token: &str) -> Result<()> {
    let safe = |s: &str| {
        !s.is_empty()
            && s.chars()
                .all(|c| c.is_ascii_alphanumeric() || "-_./~+=".contains(c))
    };
    if !safe(token) || !safe(account) {
        bail!("refusing to store a token or account name with unexpected characters");
    }
    let mut child = Command::new("security")
        .arg("-i")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .context("running security(1)")?;
    writeln!(
        child.stdin.take().expect("piped"),
        "add-generic-password -U -s {KEYCHAIN_SERVICE} -a {account} -l \"solograph mail {account}\" -w \"{token}\""
    )?;
    let out = child.wait_with_output()?;
    let err = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() || err.contains("rror") {
        bail!("Keychain write failed: {}", err.trim());
    }
    Ok(())
}

// ---- OAuth login -------------------------------------------------------------

fn pct(s: &str) -> String {
    s.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                (b as char).to_string()
            }
            _ => format!("%{b:02X}"),
        })
        .collect()
}

fn unpct(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < b.len() => {
                let hex = std::str::from_utf8(&b[i + 1..i + 3]).unwrap_or("");
                match u8::from_str_radix(hex, 16) {
                    Ok(v) => {
                        out.push(v);
                        i += 2;
                    }
                    Err(_) => out.push(b'%'),
                }
            }
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn query_param(url: &str, key: &str) -> Option<String> {
    let q = url.split_once('?')?.1;
    q.split('&').find_map(|kv| {
        let (k, v) = kv.split_once('=')?;
        (k == key).then(|| unpct(v))
    })
}

fn random_state() -> String {
    let mut buf = [0u8; 16];
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        let _ = std::io::Read::read_exact(&mut f, &mut buf);
    }
    buf.iter().map(|b| format!("{b:02x}")).collect()
}

/// The browser consent for one account: a loopback redirect on 127.0.0.1, the
/// code exchanged for a refresh token, the token into the Keychain. Returns the
/// mailbox address the token reads.
pub fn login(acct: &Account) -> Result<String> {
    let client = Client::load(acct)?;
    let server = tiny_http::Server::http("127.0.0.1:0")
        .map_err(|e| anyhow::anyhow!("cannot listen on 127.0.0.1: {e}"))?;
    let port = server
        .server_addr()
        .to_ip()
        .map(|a| a.port())
        .context("no loopback port")?;
    let redirect = format!("http://127.0.0.1:{port}");
    let state = random_state();
    let mut url = format!(
        "{}?client_id={}&redirect_uri={}&response_type=code&scope={}&access_type=offline&prompt=consent&state={}",
        client.auth_uri,
        pct(&client.id),
        pct(&redirect),
        pct(SCOPE),
        state
    );
    if let Some(e) = &acct.email {
        url.push_str(&format!("&login_hint={}", pct(e)));
    }
    eprintln!(
        "Opening the browser for {} (gmail.readonly). If it does not open:\n{url}\n",
        acct.name
    );
    let _ = Command::new("open").arg(&url).status();
    let code = loop {
        let req = server
            .recv_timeout(Duration::from_secs(300))?
            .context("no answer from the browser in 5 minutes")?;
        let path = req.url().to_string();
        if !path.contains("state=") && !path.contains("error=") {
            let _ = req.respond(tiny_http::Response::empty(404));
            continue;
        }
        let page = |msg: &str| {
            tiny_http::Response::from_string(format!("<h3>solograph mail: {msg}</h3>")).with_header(
                "Content-Type: text/html; charset=utf-8"
                    .parse::<tiny_http::Header>()
                    .expect("static header"),
            )
        };
        if let Some(err) = query_param(&path, "error") {
            let _ = req.respond(page("login refused"));
            bail!("Google refused the login: {err}");
        }
        if query_param(&path, "state").as_deref() != Some(state.as_str()) {
            let _ = req.respond(page("state mismatch, try again"));
            bail!("OAuth state mismatch");
        }
        let _ = req.respond(page("done, you can close this tab"));
        break query_param(&path, "code").context("no code in the redirect")?;
    };
    let mut resp = agent().post(&client.token_uri).send_form([
        ("code", code.as_str()),
        ("client_id", client.id.as_str()),
        ("client_secret", client.secret.as_str()),
        ("redirect_uri", redirect.as_str()),
        ("grant_type", "authorization_code"),
    ])?;
    let status = resp.status().as_u16();
    let v: Value = resp.body_mut().read_json().unwrap_or(Value::Null);
    if status != 200 {
        bail!("token exchange failed ({status}): {}", v["error"]);
    }
    let granted = v["scope"].as_str().unwrap_or("");
    if granted.split_whitespace().any(|s| s != SCOPE) {
        bail!("Google granted more than gmail.readonly ({granted}); not storing it");
    }
    let refresh = v["refresh_token"]
        .as_str()
        .context("Google sent no refresh token")?;
    let api = Google::new(&client, refresh.to_string());
    let email = api.profile()?["emailAddress"]
        .as_str()
        .unwrap_or("")
        .to_lowercase();
    if let Some(want) = &acct.email
        && !want.eq_ignore_ascii_case(&email)
    {
        bail!(
            "signed in as {email}, but account {} is {want}; nothing stored",
            acct.name
        );
    }
    keychain_set(&acct.name, refresh)?;
    Ok(email)
}

/// Take the refresh token gws already holds for this account (`gws auth
/// export --unmasked`, piped straight in, never printed) instead of a browser
/// consent. Its grant is wider (Drive, Calendar, gmail.modify), so every access
/// token made from it is narrowed at refresh time to gmail.readonly, or to
/// gmail.modify alone when the grant lacks readonly (see `Google::token`).
pub fn login_from_gws(acct: &Account) -> Result<String> {
    let client = Client::load(acct)?;
    let out = Command::new("gws")
        .args(["auth", "export", "--unmasked"])
        .env("GOOGLE_WORKSPACE_CLI_CONFIG_DIR", &acct.gws_dir)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .context("running gws auth export")?;
    if !out.status.success() {
        bail!(
            "gws auth export failed for {}: is gws logged in there?",
            acct.gws_dir.display()
        );
    }
    let raw = String::from_utf8_lossy(&out.stdout);
    let json = raw.find('{').map_or("", |i| &raw[i..]);
    let v: Value = serde_json::from_str(json).context("gws auth export did not print JSON")?;
    if v["client_id"].as_str() != Some(client.id.as_str()) {
        bail!(
            "gws holds a token for another OAuth client than {}/client_secret.json; nothing stored",
            acct.gws_dir.display()
        );
    }
    let refresh = v["refresh_token"]
        .as_str()
        .filter(|t| !t.is_empty())
        .context("gws holds no refresh token")?;
    let api = Google::new(&client, refresh.to_string());
    let email = api.profile()?["emailAddress"]
        .as_str()
        .unwrap_or("")
        .to_lowercase();
    if let Some(want) = &acct.email
        && !want.eq_ignore_ascii_case(&email)
    {
        bail!(
            "gws for {} is signed in as {email}, not {want}; nothing stored",
            acct.name
        );
    }
    keychain_set(&acct.name, refresh)?;
    Ok(email)
}

// ---- The API -------------------------------------------------------------------

pub struct Google {
    agent: ureq::Agent,
    id: String,
    secret: String,
    token_uri: String,
    refresh: String,
    query: Option<String>,
    access: Mutex<Option<(String, Instant)>>,
    /// The scope access tokens are narrowed to: SCOPE, or MODIFY once Google
    /// answered invalid_scope for SCOPE.
    scope: Mutex<&'static str>,
}

impl Google {
    fn new(c: &Client, refresh: String) -> Self {
        Self {
            agent: agent(),
            id: c.id.clone(),
            secret: c.secret.clone(),
            token_uri: c.token_uri.clone(),
            refresh,
            query: None,
            access: Mutex::new(None),
            scope: Mutex::new(SCOPE),
        }
    }

    /// The account's API, from its Keychain token.
    pub fn connect(acct: &Account) -> Result<Self> {
        let client = Client::load(acct)?;
        let refresh = keychain_get(&acct.name)?.with_context(|| {
            format!(
                "no token for {0}: run `solograph mail login --account {0}` once",
                acct.name
            )
        })?;
        let mut api = Self::new(&client, refresh);
        api.query = acct.query.clone();
        Ok(api)
    }

    fn token(&self, force: bool) -> Result<String> {
        let mut slot = self.access.lock().unwrap_or_else(|e| e.into_inner());
        if !force
            && let Some((t, until)) = slot.as_ref()
            && Instant::now() < *until
        {
            return Ok(t.clone());
        }
        let mut scope = self.scope.lock().unwrap_or_else(|e| e.into_inner());
        let v = loop {
            let mut resp = self.agent.post(&self.token_uri).send_form([
                ("client_id", self.id.as_str()),
                ("client_secret", self.secret.as_str()),
                ("refresh_token", self.refresh.as_str()),
                ("grant_type", "refresh_token"),
                // Narrow every access token to one Gmail scope, whatever the
                // refresh token was granted (one imported from gws carries more).
                ("scope", *scope),
            ])?;
            let status = resp.status().as_u16();
            let v: Value = resp.body_mut().read_json().unwrap_or(Value::Null);
            if v["access_token"].is_string() {
                break v;
            }
            if v["error"] == "invalid_scope" && *scope == SCOPE {
                *scope = MODIFY;
                continue;
            }
            bail!(
                "token refresh failed ({status}: {}); run `solograph mail login` again",
                v["error"]
            );
        };
        let t = v["access_token"].as_str().unwrap_or_default();
        let granted = v["scope"].as_str().unwrap_or(*scope);
        if granted.split_whitespace().any(|s| s != *scope) {
            bail!(
                "Google issued an access token beyond {} ({granted}); refusing it",
                *scope
            );
        }
        let ttl = v["expires_in"].as_u64().unwrap_or(3600).saturating_sub(120);
        *slot = Some((t.to_string(), Instant::now() + Duration::from_secs(ttl)));
        Ok(t.to_string())
    }

    /// GET `path` under users/me. None on 404; retries rate limits and 5xx with
    /// backoff, and a 401 once with a fresh token.
    fn get_json(&self, path: &str, query: &[(&str, &str)]) -> Result<Option<Value>> {
        let mut force = false;
        for attempt in 0..6u32 {
            let token = self.token(force)?;
            let mut req = self
                .agent
                .get(format!("{API}/{path}"))
                .header("Authorization", format!("Bearer {token}"));
            for (k, v) in query {
                req = req.query(*k, *v);
            }
            let mut resp = match req.call() {
                Ok(r) => r,
                // A dropped connection or a timeout: the same backoff as a 5xx.
                Err(_) if attempt < 5 => {
                    std::thread::sleep(Duration::from_millis(500 << attempt));
                    continue;
                }
                Err(e) => return Err(e.into()),
            };
            let status = resp.status().as_u16();
            match status {
                200 => {
                    return Ok(Some(
                        resp.body_mut()
                            .with_config()
                            .limit(64 * 1024 * 1024)
                            .read_json()?,
                    ));
                }
                404 => return Ok(None),
                401 if !force => {
                    force = true;
                    continue;
                }
                _ => {}
            }
            let body = resp.body_mut().read_to_string().unwrap_or_default();
            let retry = status == 429
                || status >= 500
                || (status == 403 && body.to_lowercase().contains("ratelimit"));
            if retry && attempt < 5 {
                std::thread::sleep(Duration::from_millis(1000 << attempt));
                continue;
            }
            let short: String = body.chars().take(300).collect();
            bail!("Gmail API {path}: HTTP {status}: {short}");
        }
        bail!("Gmail API {path}: gave up after retries")
    }

    fn must(&self, path: &str, query: &[(&str, &str)]) -> Result<Value> {
        self.get_json(path, query)?
            .with_context(|| format!("Gmail API {path}: 404"))
    }
}

impl Gmail for Google {
    fn profile(&self) -> Result<Value> {
        self.must("profile", &[])
    }

    fn labels(&self) -> Result<Value> {
        self.must("labels", &[])
    }

    fn list(&self, page: Option<&str>) -> Result<Value> {
        let mut q = vec![("maxResults", "500")];
        if let Some(p) = page {
            q.push(("pageToken", p));
        }
        if let Some(filter) = &self.query {
            q.push(("q", filter));
        }
        self.must("messages", &q)
    }

    fn get(&self, id: &str, minimal: bool) -> Result<Option<Value>> {
        let format = if minimal { "minimal" } else { "full" };
        self.get_json(&format!("messages/{id}"), &[("format", format)])
    }

    fn history(&self, start: u64, page: Option<&str>) -> Result<Option<Value>> {
        let start = start.to_string();
        let mut q = vec![("startHistoryId", start.as_str()), ("maxResults", "500")];
        if let Some(p) = page {
            q.push(("pageToken", p));
        }
        self.get_json("history", &q)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percent_round_trip_and_redirect_params() {
        assert_eq!(pct("a b/c"), "a%20b%2Fc");
        assert_eq!(unpct("4%2F0Ab-x"), "4/0Ab-x");
        let url = "/?state=abc&code=4%2F0AQ&scope=x";
        assert_eq!(query_param(url, "code").as_deref(), Some("4/0AQ"));
        assert_eq!(query_param(url, "state").as_deref(), Some("abc"));
        assert_eq!(query_param(url, "error"), None);
    }
}
