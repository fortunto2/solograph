//! Secrets never enter an index. Every text an index stores (title, summary,
//! body) passes through `redact` first, and the indexes written before this
//! existed are cleaned once on open.
//!
//! Measured on 28 Oct 2026: the session index held 12 AWS access keys, 10
//! `*_TOKEN=` / `*_SECRET=` lines, 5 passwords, 3 Telegram bot tokens, 3 OpenAI
//! keys and an Anthropic key, all searchable, and for deleted transcripts the
//! index is the only copy left anywhere.
//!
//! The rules are solo-factory's secret_guard hook (hooks/secret_guard.py), which
//! masks secrets in tool output and adapted them from ScreenShield's leak
//! detectors: the same rules, names and placeholder filter, so what the guard
//! would hide never sits in an index. One addition: `password: <value>`, under
//! the same filter (5 in the session index). Since version 2 also a JSON-quoted
//! name (`"password": "…"`), a lowercase or camelCase one (`client_secret`,
//! `apiKey`) and a Bearer header, the last two only with a digit in the value. A
//! token is replaced whole; an assignment keeps its name, so `OPENAI_API_KEY=` is still found and only the
//! value is gone. The marker is lowercase on purpose: the guard refuses to write
//! `[REDACTED:` markers into files, and code that handles them has to.

use std::borrow::Cow;
use std::ops::Range;
use std::sync::LazyLock;

use regex::Regex;

/// Bump when the rules change: indexes cleaned under an older version are
/// cleaned again on open.
pub const VERSION: i64 = 2;

const TOKEN_RULES: &[(&str, &str)] = &[
    ("aws-access-key", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    (
        "github-token",
        r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{40,})",
    ),
    ("anthropic-key", r"\bsk-ant-[A-Za-z0-9_-]{20,}"),
    ("openai-key", r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{32,}"),
    ("stripe-live-key", r"\b[sr]k_live_[0-9a-zA-Z]{20,}"),
    ("slack-token", r"\bxox[baprs]-[0-9A-Za-z-]{10,}"),
    ("google-api-key", r"\bAIza[0-9A-Za-z_-]{35}"),
    ("huggingface-token", r"\bhf_[A-Za-z0-9]{34,}"),
    ("telegram-bot-token", r"\b\d{8,10}:AA[A-Za-z0-9_-]{33}\b"),
    (
        "jwt",
        r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}",
    ),
];

/// Assignments: (rule, pattern with the value as group `v`). The name may be
/// quoted, with the quote escaped, as in JSON and in JSON inside a string.
const VALUE_RULES: &[(&str, &str)] = &[
    (
        "env-secret",
        r#"\b[A-Z][A-Z0-9_]*(?:SECRET|TOKEN|API_KEY|APIKEY|PASSWORD|PASSWD|PRIVATE_KEY|ACCESS_KEY)[A-Z0-9_]*(?:\\?["'])?\s*[:=]\s*(?:\\?["'])?(?P<v>[^\s"'`,;)\[]{12,})"#,
    ),
    (
        "dsn-password",
        r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp)://[^\s:/@]+:(?P<v>[^\s@/]{4,})@",
    ),
    (
        "password",
        r#"(?i)\b[a-z0-9_-]*(?:password|passwd|pwd)(?:\\?["'])?\s*[:=]\s*(?:\\?["'])?(?P<v>[^\s"'`,;)\[]{8,})"#,
    ),
    (
        "named-secret",
        r#"(?i)\b[a-z0-9_-]*(?:secret|token|api[_-]?key|secret[_-]?key|private[_-]?key|access[_-]?key)(?:\\?["'])?\s*[:=]\s*(?:\\?["'])?(?P<v>[a-z0-9_.~+/=-]{12,})"#,
    ),
    (
        "bearer-token",
        r"(?i)\bbearer\s+(?P<v>[a-z0-9_.~+/-]{16,}=*)",
    ),
];

static PLACEHOLDER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)x{3,}|\*{3,}|your|example|changeme|placeholder|dummy|redacted|<|>|\$|\{|\.\.\.",
    )
    .expect("static regex")
});
static DIGIT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\d").expect("static regex"));

struct Rule {
    name: &'static str,
    re: Regex,
}

fn compile(src: &[(&'static str, &str)]) -> Vec<Rule> {
    src.iter()
        .map(|(name, p)| Rule {
            name,
            re: Regex::new(p).expect("static secret rule"),
        })
        .collect()
}

static TOKENS: LazyLock<Vec<Rule>> = LazyLock::new(|| compile(TOKEN_RULES));
static VALUES: LazyLock<Vec<Rule>> = LazyLock::new(|| compile(VALUE_RULES));

/// A value counts when it is not a placeholder and mixes character classes.
fn looks_secret(v: &str) -> bool {
    // A URL is an endpoint (OAUTH_TOKEN_URL), not a secret; credentials inside
    // one are dsn-password's.
    if PLACEHOLDER.is_match(v) || v.contains("EXAMPLE") || v.contains("://") {
        return false;
    }
    let classes = [
        v.chars().any(|c| c.is_ascii_lowercase()),
        v.chars().any(|c| c.is_ascii_uppercase()),
        v.chars().any(|c| c.is_ascii_digit()),
    ];
    classes.iter().filter(|x| **x).count() >= 2
}

static KEY_HEADER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"-{5}BEGIN [A-Z ]*PRIVATE KEY-{5}").expect("static regex"));
static KEY_FOOTER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"-{5}END [A-Z ]*PRIVATE KEY-{5}").expect("static regex"));
/// The body of a key cut off before its END line: header fields and long base64
/// runs, with what separates them in a file, a JSON string or a quoted mail, and
/// the last short run.
static KEY_BODY: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"^(?:(?:\s|\\[rn]|["'>+,])*(?:(?:Proc-Type|DEK-Info): [^\n\\]*|[A-Za-z0-9+/=]{24,}))+(?:(?:\s|\\[rn])*[A-Za-z0-9+/=]+)?"#,
    )
    .expect("static regex")
});
/// A 16384-bit RSA key is 12 KB of base64; an END line further off is another key's.
const KEY_SPAN: usize = 16 * 1024;

/// Private keys: header to END line. A header alone, a sentence about the format or
/// a cut paste, takes only the key text right after it: the rule used to run to the
/// end of the document and took the rest of the session with it.
fn key_blocks(text: &str) -> Vec<Range<usize>> {
    let mut out: Vec<Range<usize>> = Vec::new();
    let headers: Vec<_> = KEY_HEADER.find_iter(text).collect();
    for (i, h) in headers.iter().enumerate() {
        // A key's END line comes before the next key's header.
        let next = headers.get(i + 1).map_or(text.len(), |n| n.start());
        let rest = &text[h.end()..next];
        let len = KEY_FOOTER
            .find(rest)
            .filter(|f| f.start() <= KEY_SPAN)
            .or_else(|| KEY_BODY.find(rest))
            .map_or(0, |m| m.end());
        out.push(h.start()..h.end() + len);
    }
    out
}

/// Long and mixed enough to be nothing but this secret wherever it stands. A short
/// password (`postgres`, `pass`) is also a word, and is hidden only in its place.
fn unmistakable(v: &str) -> bool {
    v.len() >= 12 && looks_secret(v) && DIGIT.is_match(v)
}

/// Every occurrence of `v` that is not part of a longer word.
fn occurrences<'a>(text: &'a str, v: &'a str) -> impl Iterator<Item = Range<usize>> + 'a {
    let word = |c: char| c.is_alphanumeric() || c == '_';
    text.match_indices(v)
        .map(|(at, m)| at..at + m.len())
        .filter(move |r| {
            !text[..r.start].chars().next_back().is_some_and(word)
                && !text[r.end..].chars().next().is_some_and(word)
        })
}

/// Every (rule, place) of a secret in `text`.
fn find(text: &str) -> Vec<(&'static str, Range<usize>)> {
    let mut out: Vec<(&'static str, Range<usize>)> = key_blocks(text)
        .into_iter()
        .map(|r| ("private-key-block", r))
        .collect();
    for r in TOKENS.iter() {
        for m in r.re.find_iter(text) {
            let v = m.as_str();
            if r.name == "aws-access-key" && v.contains("EXAMPLE") {
                continue;
            }
            if matches!(r.name, "openai-key" | "jwt") && !DIGIT.is_match(v) {
                continue;
            }
            out.push((r.name, m.range()));
        }
    }
    for r in VALUES.iter() {
        for c in r.re.captures_iter(text) {
            let Some(m) = c.name("v") else { continue };
            // In JSON inside a string the closing quote is `\"`: its backslash is
            // not the value's.
            let v = m.as_str().trim_end_matches('\\');
            let keep = match r.name {
                "dsn-password" => !PLACEHOLDER.is_match(v),
                // Names ordinary code uses for variables too: `token = next_token`.
                "named-secret" | "bearer-token" => looks_secret(v) && DIGIT.is_match(v),
                _ => looks_secret(v),
            };
            let at = m.start()..m.start() + v.len();
            if !keep
                || out
                    .iter()
                    .any(|(_, o)| o.start <= at.start && at.end <= o.end)
            {
                continue;
            }
            if unmistakable(v) {
                out.extend(occurrences(text, v).map(|o| (r.name, o)));
            }
            out.push((r.name, at));
        }
    }
    out
}

/// The text with every secret replaced by `[redacted:<rule>]`, each in its place.
/// Borrowed when nothing matched, which is nearly always.
pub fn redact(text: &str) -> Cow<'_, str> {
    let mut hits = find(text);
    if hits.is_empty() {
        return Cow::Borrowed(text);
    }
    // Overlapping places become one, named by the first and longest.
    hits.sort_by_key(|(_, r)| (r.start, std::cmp::Reverse(r.end)));
    let mut merged: Vec<(&'static str, Range<usize>)> = Vec::new();
    for (rule, r) in hits {
        match merged.last_mut() {
            Some((_, last)) if r.start < last.end => last.end = last.end.max(r.end),
            _ => merged.push((rule, r)),
        }
    }
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0;
    for (rule, r) in merged {
        out.push_str(&text[cursor..r.start]);
        out.push_str(&format!("[redacted:{rule}]"));
        cursor = r.end;
    }
    out.push_str(&text[cursor..]);
    Cow::Owned(out)
}

#[cfg(test)]
mod tests {
    use super::redact;

    #[test]
    fn every_token_format_is_redacted_whole() {
        for (text, rule) in [
            ("key AKIAZ7Q3LMN4PQR8STUV here", "aws-access-key"),
            ("ghp_abcdefghijklmnopqrstuvwxyz0123456789AB", "github-token"),
            ("sk_live_abcdefghijklmnopqrstuv", "stripe-live-key"),
            ("xoxb-1234567890-abcdefghij", "slack-token"),
            ("sk-ant-api03-abcdefghijklmnopqrstuvwxyz", "anthropic-key"),
            ("sk-proj-abcdefghijklmnopqrstuvwxyz0123456789", "openai-key"),
            ("AIzaSyA1234567890abcdefghijklmnopqrstuv", "google-api-key"),
            ("hf_abcdefghijklmnopqrstuvwxyz01234567", "huggingface-token"),
            (
                "bot 123456789:AAabcdefghijklmnopqrstuvwxyz0123456 ok",
                "telegram-bot-token",
            ),
            ("eyJhbGciOiJIUzI1.eyJzdWIiOiIxMjM0.abcdefghijklmnop", "jwt"),
        ] {
            let out = redact(text);
            assert!(out.contains(&format!("[redacted:{rule}]")), "{rule}: {out}");
        }
    }

    #[test]
    fn an_assignment_keeps_its_name_and_loses_its_value() {
        assert_eq!(
            redact("export OPENAI_API_KEY=abcd1234EFGH5678"),
            "export OPENAI_API_KEY=[redacted:env-secret]"
        );
        assert_eq!(
            redact("password: Hunter2hunter"),
            "password: [redacted:password]"
        );
        assert_eq!(
            redact("postgres://admin:s3cretPass@db.example.com:5432/app"),
            "postgres://admin:[redacted:dsn-password]@db.example.com:5432/app"
        );
    }

    #[test]
    fn a_private_key_block_goes_whole() {
        let text = "before\n-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAAA\n-----END OPENSSH PRIVATE KEY-----\nafter";
        assert_eq!(redact(text), "before\n[redacted:private-key-block]\nafter");
    }

    #[test]
    fn placeholders_documentation_keys_and_prose_are_left_alone() {
        for text in [
            "Run the agent in a sandbox; the token budget is 4096.",
            "Set OPENAI_API_KEY in your shell, never in the repo.",
            "OPENAI_API_KEY=your-key-goes-here and API_TOKEN=${{ secrets.TOKEN }}",
            "AWS docs use AKIAIOSFODNN7EXAMPLE as the sample key",
            "password: changeme123 and PASSWORD=xxxxxxxxxxxx",
            "postgres://user:<password>@localhost/db",
            "OAUTH_TOKEN_URL = \"https://api.producthunt.com/v2/oauth/token\"",
            "sk-proj-abcdefghijklmnopqrstuvwxyzabcdefgh has no digit, so it is not a key",
            "песочница для агента на маке",
        ] {
            assert_eq!(redact(text), text);
        }
    }

    #[test]
    fn redaction_is_idempotent() {
        let once =
            redact("API_TOKEN=abcdEFGH12345678 and sk-proj-abcdefghijklmnopqrstuvwxyz0123456789")
                .into_owned();
        assert!(
            once.contains("[redacted:env-secret]") && once.contains("[redacted:openai-key]"),
            "{once}"
        );
        assert_eq!(redact(&once), once);
    }

    #[test]
    fn a_short_password_is_hidden_in_its_place_and_stays_a_word_elsewhere() {
        let w = "postgres";
        let text = format!("{w}ql://{w}:{w}@localhost/db then the {w} migration, bypass and all");
        assert_eq!(
            redact(&text),
            format!(
                "{w}ql://{w}:[redacted:dsn-password]@localhost/db then the {w} migration, bypass and all"
            )
        );
    }

    #[test]
    fn a_long_secret_is_hidden_again_where_it_repeats() {
        let v = ["Zx81", "kjQ7", "mmW2", "pp"].concat();
        let out = redact(&format!("DB_PASSWORD={v}\nthen I typed {v}, not {v}s")).into_owned();
        assert_eq!(
            out,
            format!(
                "DB_PASSWORD=[redacted:env-secret]\nthen I typed [redacted:env-secret], not {v}s"
            )
        );
    }

    #[test]
    fn json_lowercase_and_bearer_secrets_are_hidden() {
        let v = ["a1B2", "c3D4", "e5F6", "g7H8"].concat();
        for (text, rule) in [
            (format!(r#"{{"password": "{v}"}}"#), "password"),
            (format!(r#"{{"OPENAI_API_KEY": "{v}"}}"#), "env-secret"),
            (format!(r#"{{\"db_password\":\"{v}\"}}"#), "password"),
            (format!("client_secret={v}"), "named-secret"),
            (format!("apiKey: '{v}'"), "named-secret"),
            (format!("Authorization: Bearer {v}"), "bearer-token"),
        ] {
            assert_eq!(
                redact(&text),
                text.replace(&v, &format!("[redacted:{rule}]"))
            );
        }
    }

    #[test]
    fn code_that_only_names_a_token_is_left_alone() {
        for text in [
            "let token = self.next_token();",
            "api_key = os.environ.get(NAME)",
            "max_tokens: 200000",
            "send it as a bearer authorization header",
        ] {
            assert_eq!(redact(text), text);
        }
    }

    #[test]
    fn a_key_header_without_its_end_takes_only_the_key() {
        let head = format!("{0}BEGIN PRIVATE KEY{0}", "-".repeat(5));
        assert_eq!(
            redact(&format!(
                "a file starts with {head} and the decision was FTS5"
            )),
            "a file starts with [redacted:private-key-block] and the decision was FTS5"
        );
        let body = format!(
            "{}\n{}\nQm9",
            "MIIEvQIBADANBgkq".repeat(4),
            "hkiG9w0BAQEFAASC".repeat(4)
        );
        assert_eq!(
            redact(&format!("{head}\n{body}\n\n(cut) we kept FTS5")),
            "[redacted:private-key-block]\n\n(cut) we kept FTS5"
        );
    }
}
