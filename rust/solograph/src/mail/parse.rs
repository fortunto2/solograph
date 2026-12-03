//! A Gmail API message (`users.messages.get`, format=full) as the row the index
//! keeps: headers, addresses, the plain-text body. Pure functions over JSON, so the
//! fake API in the tests and the real one go through the same code.

use std::sync::LazyLock;

use base64::Engine;
use regex::Regex;
use serde_json::Value;

/// Bodies past this many bytes are cut: a newsletter's tail does not help a search,
/// and one 5 MB message would be a tenth of the index.
pub const BODY_CAP: usize = 64 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Addr {
    pub name: String,
    pub email: String,
}

#[derive(Debug, Clone, Default)]
pub struct Message {
    pub id: String,
    pub thread_id: String,
    pub history_id: u64,
    pub date_ms: i64,
    pub labels: Vec<String>,
    pub from: Vec<Addr>,
    pub to: Vec<Addr>,
    pub cc: Vec<Addr>,
    pub subject: String,
    pub snippet: String,
    pub body: String,
    pub attachments: Vec<String>,
}

/// A number Gmail sends as a string ("historyId": "12345").
pub fn num(v: &Value) -> u64 {
    match v {
        Value::String(s) => s.parse().unwrap_or(0),
        Value::Number(n) => n.as_u64().unwrap_or(0),
        _ => 0,
    }
}

pub fn label_ids(v: &Value) -> Vec<String> {
    v.as_array()
        .into_iter()
        .flatten()
        .filter_map(|l| l.as_str().map(String::from))
        .collect()
}

pub fn message(v: &Value) -> Message {
    let payload = &v["payload"];
    let header = |name: &str| -> String {
        payload["headers"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|h| {
                h["name"]
                    .as_str()
                    .is_some_and(|n| n.eq_ignore_ascii_case(name))
            })
            .and_then(|h| h["value"].as_str())
            .unwrap_or("")
            .to_string()
    };
    let (mut plain, mut html, mut attachments) = (String::new(), String::new(), Vec::new());
    walk(payload, &mut plain, &mut html, &mut attachments);
    let body = if plain.trim().is_empty() {
        html_to_text(&html)
    } else {
        plain
    };
    Message {
        id: v["id"].as_str().unwrap_or("").to_string(),
        thread_id: v["threadId"].as_str().unwrap_or("").to_string(),
        history_id: num(&v["historyId"]),
        date_ms: num(&v["internalDate"]) as i64,
        labels: label_ids(&v["labelIds"]),
        from: addresses(&header("From")),
        to: addresses(&header("To")),
        cc: addresses(&header("Cc")),
        subject: header("Subject"),
        snippet: html_entities(v["snippet"].as_str().unwrap_or("")),
        body: clip(&strip_quoted(&body), BODY_CAP),
        attachments,
    }
}

/// Every text/plain and text/html leaf, in order; file names of attachments.
fn walk(part: &Value, plain: &mut String, html: &mut String, files: &mut Vec<String>) {
    if let Some(parts) = part["parts"].as_array() {
        for p in parts {
            walk(p, plain, html, files);
        }
        return;
    }
    if let Some(f) = part["filename"].as_str().filter(|f| !f.is_empty()) {
        files.push(f.to_string());
        return;
    }
    let Some(data) = part["body"]["data"].as_str() else {
        return;
    };
    let text = decode(data);
    match part["mimeType"].as_str().unwrap_or("") {
        "text/plain" => push(plain, &text),
        "text/html" => push(html, &text),
        _ => {}
    }
}

fn push(into: &mut String, text: &str) {
    if !into.is_empty() {
        into.push('\n');
    }
    into.push_str(text);
}

/// Gmail's base64url, with or without padding; bad bytes become U+FFFD.
pub fn decode(data: &str) -> String {
    let clean: String = data.chars().filter(|c| !c.is_whitespace()).collect();
    let bytes = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(clean.trim_end_matches('='))
        .unwrap_or_default();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// `"Doe, Jane" <jane@x.com>, bob@y.org` → two addresses. Commas inside quotes or
/// angle brackets do not split.
pub fn addresses(header: &str) -> Vec<Addr> {
    let mut out = Vec::new();
    let (mut cur, mut quoted, mut angle) = (String::new(), false, false);
    for c in header.chars() {
        match c {
            '"' => quoted = !quoted,
            '<' if !quoted => angle = true,
            '>' if !quoted => angle = false,
            ',' | ';' if !quoted && !angle => {
                out.extend(one_address(&cur));
                cur.clear();
                continue;
            }
            _ => {}
        }
        cur.push(c);
    }
    out.extend(one_address(&cur));
    out
}

fn one_address(raw: &str) -> Option<Addr> {
    let raw = raw.trim();
    if raw.is_empty() {
        return None;
    }
    let (name, email) = match (raw.rfind('<'), raw.rfind('>')) {
        (Some(a), Some(b)) if a < b => (raw[..a].trim(), raw[a + 1..b].trim()),
        _ => ("", raw),
    };
    let email = email.to_lowercase();
    if !email.contains('@') {
        return None;
    }
    Some(Addr {
        name: name.trim_matches('"').trim().replace("\\\"", "\""),
        email,
    })
}

/// Lines a reply quotes (`> …`) are already indexed under the message they quote.
fn strip_quoted(body: &str) -> String {
    let lines: Vec<&str> = body
        .lines()
        .filter(|l| !l.trim_start().starts_with('>'))
        .collect();
    lines.join("\n").trim().to_string()
}

fn clip(text: &str, max: usize) -> String {
    if text.len() <= max {
        return text.to_string();
    }
    let mut end = max;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_string()
}

static DROP: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?is)<(script|style|head)\b.*?</(script|style|head)\s*>|<!--.*?-->")
        .expect("static regex")
});
static BREAK: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)<br\s*/?>|</(p|div|tr|li|h[1-6]|table)\s*>").expect("static regex")
});
static TAG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"<[^>]*>").expect("static regex"));
static SPACES: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[ \t\u{a0}]+").expect("static regex"));
static BLANKS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\n\s*\n+").expect("static regex"));

/// An HTML-only message as text: enough for a search to match its words.
pub fn html_to_text(html: &str) -> String {
    let t = DROP.replace_all(html, " ");
    let t = BREAK.replace_all(&t, "\n");
    let t = TAG.replace_all(&t, " ");
    let t = html_entities(&t);
    let t = SPACES.replace_all(&t, " ");
    let lines: Vec<&str> = t.lines().map(str::trim).collect();
    BLANKS
        .replace_all(&lines.join("\n"), "\n\n")
        .trim()
        .to_string()
}

static ENTITY: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"&(#x[0-9a-fA-F]+|#\d+|[a-zA-Z]+);").expect("static regex"));

pub fn html_entities(text: &str) -> String {
    ENTITY
        .replace_all(text, |c: &regex::Captures| {
            let e = &c[1];
            let ch = if let Some(h) = e.strip_prefix("#x").or_else(|| e.strip_prefix("#X")) {
                u32::from_str_radix(h, 16).ok().and_then(char::from_u32)
            } else if let Some(d) = e.strip_prefix('#') {
                d.parse().ok().and_then(char::from_u32)
            } else {
                match e {
                    "amp" => Some('&'),
                    "lt" => Some('<'),
                    "gt" => Some('>'),
                    "quot" => Some('"'),
                    "apos" => Some('\''),
                    "nbsp" => Some(' '),
                    "mdash" => Some('—'),
                    "ndash" => Some('–'),
                    "laquo" => Some('«'),
                    "raquo" => Some('»'),
                    _ => None,
                }
            };
            ch.map_or_else(|| c[0].to_string(), String::from)
        })
        .into_owned()
}
