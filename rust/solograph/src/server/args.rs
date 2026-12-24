//! The arguments of each tool, and their descriptions as clients see them.

use schemars::JsonSchema;
use serde::Deserialize;

/// Arguments as clients send them, not only as the schema says. Some clients
/// sent numbers and booleans as strings ("10", "true") in 2026, and an empty
/// filter string meant "no filter" to the Python server; strict types turned
/// both into errors or into zero results (review, 28 Oct 2026).
mod lenient {
    use serde::{Deserialize, Deserializer, de::Error};
    use serde_json::Value;

    pub fn usize<'de, D: Deserializer<'de>>(d: D) -> Result<usize, D::Error> {
        match Value::deserialize(d)? {
            Value::Number(n) => n
                .as_u64()
                .map(|n| n as usize)
                .ok_or_else(|| D::Error::custom("not a count")),
            Value::String(s) => s.trim().parse().map_err(D::Error::custom),
            _ => Err(D::Error::custom("expected a number")),
        }
    }

    pub fn bool<'de, D: Deserializer<'de>>(d: D) -> Result<bool, D::Error> {
        match Value::deserialize(d)? {
            Value::Bool(b) => Ok(b),
            Value::String(s) => match s.trim() {
                "true" | "1" | "yes" => Ok(true),
                "false" | "0" | "no" | "" => Ok(false),
                other => Err(D::Error::custom(format!("not a boolean: {other}"))),
            },
            Value::Number(n) => Ok(n.as_i64() != Some(0)),
            _ => Err(D::Error::custom("expected a boolean")),
        }
    }

    /// Tags as a list or as one comma-separated string.
    pub fn tags<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<String>, D::Error> {
        Ok(match Option::<Value>::deserialize(d)? {
            Some(Value::Array(a)) => a
                .into_iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect(),
            Some(Value::String(s)) => s.split(',').map(|t| t.trim().to_string()).collect(),
            _ => Vec::new(),
        })
    }

    /// "" and null are no filter.
    pub fn filter<'de, D: Deserializer<'de>>(d: D) -> Result<Option<String>, D::Error> {
        Ok(Option::<String>::deserialize(d)?.filter(|s| !s.trim().is_empty()))
    }
}

fn five() -> usize {
    5
}
fn twenty() -> usize {
    20
}
fn map_budget() -> usize {
    crate::portfolio::map::DEFAULT_BUDGET
}

#[derive(Deserialize, JsonSchema)]
pub struct KbSearchArgs {
    /// Search words (e.g. "privacy architecture", "агент память")
    pub(super) query: String,
    /// Number of results (default 5)
    #[serde(default = "five", deserialize_with = "lenient::usize")]
    pub(super) n_results: usize,
    /// Filter by frontmatter `type` (substring match)
    #[serde(default, deserialize_with = "lenient::filter")]
    pub(super) doc_type: Option<String>,
    /// Add up to 3 pages linked to or from the top hits ([[wikilinks]]), marked `graph_source`
    #[serde(default, deserialize_with = "lenient::bool")]
    pub(super) expand_graph: bool,
    /// Only files under this path prefix (e.g. "wiki/")
    #[serde(default, deserialize_with = "lenient::filter")]
    pub(super) path: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
pub struct SessionSearchArgs {
    /// Search words (e.g. "hubspot webhook", "транскрипция midi")
    pub(super) query: String,
    /// Number of results (default 5)
    #[serde(default = "five", deserialize_with = "lenient::usize")]
    pub(super) n_results: usize,
    /// Filter by project name, substring (e.g. "life2film")
    #[serde(default, deserialize_with = "lenient::filter")]
    pub(super) project: Option<String>,
    /// A session_id from a result (or its first characters): read that session's
    /// passages matching `query` instead of searching
    #[serde(default, deserialize_with = "lenient::filter")]
    pub(super) session_id: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
pub struct SymbolSearchArgs {
    /// Words or an identifier (e.g. "auth middleware", "MontageProfile")
    pub(super) query: String,
    /// Limit to one project (exact registry name)
    #[serde(default, deserialize_with = "lenient::filter")]
    pub(super) project: Option<String>,
    /// "function", "class" or "protocol"
    #[serde(default, deserialize_with = "lenient::filter")]
    pub(super) kind: Option<String>,
    /// Number of results (default 20)
    #[serde(default = "twenty", deserialize_with = "lenient::usize")]
    pub(super) n_results: usize,
    /// "search" (default): matching definitions. "map": the files of `project` that
    /// match `query`, each with its signatures, as text
    #[serde(default, deserialize_with = "lenient::filter")]
    pub(super) mode: Option<String>,
    /// For "map": the most tokens the map may take (default 2700)
    #[serde(default = "map_budget", deserialize_with = "lenient::usize")]
    pub(super) budget: usize,
}

#[derive(Deserialize, JsonSchema)]
pub struct ProjectInfoArgs {
    /// One project: its registry entry, stack, languages, layers, dependencies
    #[serde(default, deserialize_with = "lenient::filter")]
    pub(super) name: Option<String>,
    /// A package name or part of one: every project that uses it (e.g. "supabase"),
    /// from the manifests git tracks at any depth
    #[serde(default, deserialize_with = "lenient::filter")]
    pub(super) package: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
pub struct SourceSearchArgs {
    /// Search words (e.g. "startup idea", "revenue growth"). Omit, with no
    /// `related`, for the sources and their topics.
    #[serde(default, deserialize_with = "lenient::filter")]
    pub(super) query: Option<String>,
    /// Only this source (e.g. "youtube", "telegram")
    #[serde(default, deserialize_with = "lenient::filter")]
    pub(super) source: Option<String>,
    /// A video URL or id: videos sharing its topics instead of a search
    #[serde(default, deserialize_with = "lenient::filter")]
    pub(super) related: Option<String>,
    /// Number of results (default 5)
    #[serde(default = "five", deserialize_with = "lenient::usize")]
    pub(super) n_results: usize,
}

fn ten() -> usize {
    10
}

#[derive(Deserialize, JsonSchema)]
pub struct MailSearchArgs {
    /// Words plus Gmail operators: from: to: label: in: is: has:attachment after:YYYY-MM-DD
    /// before: newer_than:7d older_than: account: (e.g. "invoice from:acme newer_than:30d")
    #[serde(default)]
    pub(super) query: String,
    /// Only this mailbox (an account name from `solograph mail status`)
    #[serde(default, deserialize_with = "lenient::filter")]
    pub(super) account: Option<String>,
    /// A thread id or message id from a result: read that whole thread, bodies included,
    /// instead of searching
    #[serde(default, deserialize_with = "lenient::filter")]
    pub(super) thread_id: Option<String>,
    /// Number of results (default 10)
    #[serde(default = "ten", deserialize_with = "lenient::usize")]
    pub(super) n_results: usize,
}

fn fourteen() -> usize {
    14
}
fn seven() -> usize {
    7
}
fn four() -> usize {
    4
}
fn third() -> f64 {
    0.3
}
fn two() -> f64 {
    2.0
}

#[derive(Deserialize, JsonSchema)]
pub struct MetricsQueryArgs {
    /// Only this product, e.g. life2film, superduperai, starlapse (the key's second segment)
    #[serde(default, deserialize_with = "lenient::filter")]
    pub(super) product: Option<String>,
    /// SQL LIKE on the metric key, e.g. "search.life2film.%", "traffic.%.web.people_7d_avg", "store.%installs%"
    #[serde(default, deserialize_with = "lenient::filter")]
    pub(super) metric_like: Option<String>,
    /// Days back from the latest snapshot (default 14)
    #[serde(default = "fourteen", deserialize_with = "lenient::usize")]
    pub(super) days: usize,
}

#[derive(Deserialize, JsonSchema)]
pub struct MetricsDigestArgs {
    /// Baseline: the mean of this many days before the latest (default 7)
    #[serde(default = "seven", deserialize_with = "lenient::usize")]
    pub(super) baseline_days: usize,
    /// Smallest relative move to report, 0.3 = 30% (default 0.3)
    #[serde(default = "third")]
    pub(super) min_pct: f64,
    /// Smallest absolute move to report (default 2): small counts move by noise
    #[serde(default = "two")]
    pub(super) min_abs: f64,
    /// Only this product
    #[serde(default, deserialize_with = "lenient::filter")]
    pub(super) product: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
pub struct HypothesesArgs {
    /// open (default), due (open and past the deadline: read the verdict now), or all
    #[serde(default, deserialize_with = "lenient::filter")]
    pub(super) status: Option<String>,
    /// Only this product
    #[serde(default, deserialize_with = "lenient::filter")]
    pub(super) product: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
pub struct YoutubeFreshArgs {
    /// Videos published in the last N days (default 4)
    #[serde(default = "four", deserialize_with = "lenient::usize")]
    pub(super) days: usize,
}

#[derive(Deserialize, JsonSchema)]
pub struct PeopleSearchArgs {
    /// Words that must all appear in the name, other names or one-line description
    /// (headline, role, location, where met), e.g. "security CISO", "Wallarm", "Идрисов"
    pub(super) query: String,
    /// Number of results (default 10)
    #[serde(default = "ten", deserialize_with = "lenient::usize")]
    pub(super) n_results: usize,
    /// Only people from this source, e.g. linkedin, telegram, gmail-gws-sd, whatsapp, events
    #[serde(default, deserialize_with = "lenient::filter")]
    pub(super) source: Option<String>,
    /// Only this warm: hot (two-way in the last 90 days), warm (hot or warm: two-way ever, met,
    /// introduced, a client, his circle), cold (only on a list: guest list, LinkedIn, one-way mail)
    #[serde(default, deserialize_with = "lenient::filter")]
    pub(super) warmth: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
pub struct CaptureArgs {
    /// What it is about, in the words someone would search for it by
    pub(super) title: String,
    /// The note itself, markdown: the decision and its reason, the finding, the handoff
    pub(super) text: String,
    /// Tags, a list or "a, b" (optional; `brain` is always added)
    #[serde(default, deserialize_with = "lenient::tags")]
    pub(super) tags: Vec<String>,
    /// One of note, decision, finding, handoff, idea (default note)
    #[serde(default, deserialize_with = "lenient::filter")]
    pub(super) kind: Option<String>,
    /// The registry topic this is about, `id` or `id#n` (optional): the registry then lists
    /// the note under it (`task show <id>`), next to that topic's swarm tasks
    #[serde(default, deserialize_with = "lenient::filter")]
    pub(super) topic: Option<String>,
}
