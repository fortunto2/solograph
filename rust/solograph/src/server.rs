//! The MCP server: five tools, one per question an agent brings (a past
//! conversation, a note, a definition, a talk, a project). Twelve until 0.17: agents
//! called five of them in two months, and with tool search the agent picks from
//! names alone. A list comes back as one JSON text block per item plus
//! `structuredContent: {"result": [...]}`, a dict as one JSON text block.

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

use anyhow::Result;
use rmcp::handler::server::{common::Extension, router::tool::ToolRouter, wrapper::Parameters};
use rmcp::model::{CallToolResult, ContentBlock, Implementation, ServerCapabilities, ServerConfig};
use rmcp::{ErrorData, ServerHandler, tool, tool_handler, tool_router};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::kb::KnowledgeBase;
use crate::paths::{env_path, home};
use crate::portfolio::Portfolio;
use crate::sessions::SessionSearch;
use crate::sources::SourceIndex;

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
    query: String,
    /// Number of results (default 5)
    #[serde(default = "five", deserialize_with = "lenient::usize")]
    n_results: usize,
    /// Filter by frontmatter `type` (substring match)
    #[serde(default, deserialize_with = "lenient::filter")]
    doc_type: Option<String>,
    /// Add up to 3 pages linked to or from the top hits ([[wikilinks]]), marked `graph_source`
    #[serde(default, deserialize_with = "lenient::bool")]
    expand_graph: bool,
    /// Only files under this path prefix (e.g. "wiki/")
    #[serde(default, deserialize_with = "lenient::filter")]
    path: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
pub struct SessionSearchArgs {
    /// Search words (e.g. "hubspot webhook", "транскрипция midi")
    query: String,
    /// Number of results (default 5)
    #[serde(default = "five", deserialize_with = "lenient::usize")]
    n_results: usize,
    /// Filter by project name, substring (e.g. "life2film")
    #[serde(default, deserialize_with = "lenient::filter")]
    project: Option<String>,
    /// A session_id from a result (or its first characters): read that session's
    /// passages matching `query` instead of searching
    #[serde(default, deserialize_with = "lenient::filter")]
    session_id: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
pub struct SymbolSearchArgs {
    /// Words or an identifier (e.g. "auth middleware", "MontageProfile")
    query: String,
    /// Limit to one project (exact registry name)
    #[serde(default, deserialize_with = "lenient::filter")]
    project: Option<String>,
    /// "function", "class" or "protocol"
    #[serde(default, deserialize_with = "lenient::filter")]
    kind: Option<String>,
    /// Number of results (default 20)
    #[serde(default = "twenty", deserialize_with = "lenient::usize")]
    n_results: usize,
    /// "search" (default): matching definitions. "map": the files of `project` that
    /// match `query`, each with its signatures, as text
    #[serde(default, deserialize_with = "lenient::filter")]
    mode: Option<String>,
    /// For "map": the most tokens the map may take (default 2700)
    #[serde(default = "map_budget", deserialize_with = "lenient::usize")]
    budget: usize,
}

#[derive(Deserialize, JsonSchema)]
pub struct ProjectInfoArgs {
    /// One project: its registry entry, stack, languages, layers, dependencies
    #[serde(default, deserialize_with = "lenient::filter")]
    name: Option<String>,
    /// A package name or part of one: every project that uses it (e.g. "supabase")
    #[serde(default, deserialize_with = "lenient::filter")]
    package: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
pub struct SourceSearchArgs {
    /// Search words (e.g. "startup idea", "revenue growth"). Omit, with no
    /// `related`, for the sources and their topics.
    #[serde(default, deserialize_with = "lenient::filter")]
    query: Option<String>,
    /// Only this source (e.g. "youtube", "telegram")
    #[serde(default, deserialize_with = "lenient::filter")]
    source: Option<String>,
    /// A video URL or id: videos sharing its topics instead of a search
    #[serde(default, deserialize_with = "lenient::filter")]
    related: Option<String>,
    /// Number of results (default 5)
    #[serde(default = "five", deserialize_with = "lenient::usize")]
    n_results: usize,
}

fn ten() -> usize {
    10
}

#[derive(Deserialize, JsonSchema)]
pub struct MailSearchArgs {
    /// Words plus Gmail operators: from: to: label: in: is: has:attachment after:YYYY-MM-DD
    /// before: newer_than:7d older_than: account: (e.g. "invoice from:acme newer_than:30d")
    #[serde(default)]
    query: String,
    /// Only this mailbox (an account name from `solograph mail status`)
    #[serde(default, deserialize_with = "lenient::filter")]
    account: Option<String>,
    /// A thread id or message id from a result: read that whole thread, bodies included,
    /// instead of searching
    #[serde(default, deserialize_with = "lenient::filter")]
    thread_id: Option<String>,
    /// Number of results (default 10)
    #[serde(default = "ten", deserialize_with = "lenient::usize")]
    n_results: usize,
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
    product: Option<String>,
    /// SQL LIKE on the metric key, e.g. "search.life2film.%", "traffic.%.web.people_7d_avg", "store.%installs%"
    #[serde(default, deserialize_with = "lenient::filter")]
    metric_like: Option<String>,
    /// Days back from the latest snapshot (default 14)
    #[serde(default = "fourteen", deserialize_with = "lenient::usize")]
    days: usize,
}

#[derive(Deserialize, JsonSchema)]
pub struct MetricsDigestArgs {
    /// Baseline: the mean of this many days before the latest (default 7)
    #[serde(default = "seven", deserialize_with = "lenient::usize")]
    baseline_days: usize,
    /// Smallest relative move to report, 0.3 = 30% (default 0.3)
    #[serde(default = "third")]
    min_pct: f64,
    /// Smallest absolute move to report (default 2): small counts move by noise
    #[serde(default = "two")]
    min_abs: f64,
    /// Only this product
    #[serde(default, deserialize_with = "lenient::filter")]
    product: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
pub struct HypothesesArgs {
    /// open (default), due (open and past the deadline: read the verdict now), or all
    #[serde(default, deserialize_with = "lenient::filter")]
    status: Option<String>,
    /// Only this product
    #[serde(default, deserialize_with = "lenient::filter")]
    product: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
pub struct YoutubeFreshArgs {
    /// Videos published in the last N days (default 4)
    #[serde(default = "four", deserialize_with = "lenient::usize")]
    days: usize,
}

#[derive(Deserialize, JsonSchema)]
pub struct PeopleSearchArgs {
    /// Words that must all appear in the name, other names or one-line description
    /// (headline, role, location, where met), e.g. "security CISO", "Wallarm", "Идрисов"
    query: String,
    /// Number of results (default 10)
    #[serde(default = "ten", deserialize_with = "lenient::usize")]
    n_results: usize,
    /// Only people from this source, e.g. linkedin, telegram, gmail-gws-sd, whatsapp, events
    #[serde(default, deserialize_with = "lenient::filter")]
    source: Option<String>,
    /// Only this warm: hot (two-way in the last 90 days), warm (hot or warm: two-way ever, met,
    /// introduced, a client, his circle), cold (only on a list: guest list, LinkedIn, one-way mail)
    #[serde(default, deserialize_with = "lenient::filter")]
    warmth: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
pub struct CaptureArgs {
    /// What it is about, in the words someone would search for it by
    title: String,
    /// The note itself, markdown: the decision and its reason, the finding, the handoff
    text: String,
    /// Tags, a list or "a, b" (optional; `brain` is always added)
    #[serde(default, deserialize_with = "lenient::tags")]
    tags: Vec<String>,
    /// One of note, decision, finding, handoff, idea (default note)
    #[serde(default, deserialize_with = "lenient::filter")]
    kind: Option<String>,
    /// The registry topic this is about, `id` or `id#n` (optional): the registry then lists
    /// the note under it (`task show <id>`), next to that topic's swarm tasks
    #[serde(default, deserialize_with = "lenient::filter")]
    topic: Option<String>,
}

/// What the client is told at connect. With tool search on (Claude Code's
/// default) the agent sees only tool names and this text until it loads a tool,
/// so it says when to reach for each one, search words first.
const INSTRUCTIONS: &str =
    "solograph searches this user's own past work, offline. Before answering \
from scratch, search it when the request leans on something earlier: \"as we did\", \"what did \
we decide\", \"that script\", a name or id from before.
- session_search: past Claude Code conversations, every prompt and answer (decisions, commands, \
paths, ids). The session you are in is left out.
- kb_search: the user's notes and wiki (markdown).
- symbol_search: where a function or class is defined, across all the user's repositories; with \
`mode: \"map\"` and a `project`, that repository's files ranked for a question, each with its \
signatures: one call to find where to look in a repository you do not know.
- source_search: indexed YouTube talks, Telegram, ProductHunt, TrustMRR.
- project_info: the user's projects: the list, one project's stack and layers, who uses a package.
Matching is by words (BM25 over Russian and English stems), not by meaning: use the words the \
text itself would contain, and try the other language when nothing comes back.";

/// Added to INSTRUCTIONS when the KB has a brain.
const BRAIN_INSTRUCTIONS: &str = "This KB is a brain: call brain_start once before work on the user's \
projects, notes, decisions, tasks or clients (the map of what lives where), and capture to leave \
a decision, finding or handoff for later sessions and other agents.";

/// Added when a mail index exists.
const MAIL_INSTRUCTIONS: &str = "- mail_search: the user's Gmail boxes, a local index (Gmail operators work); \
mail_people: correspondents; mail_graph: a person's contacts, first contact, or the chain between two; \
mail_inbox: what matters now and a plan for the rest; \
mail_attachment: list or fetch an attachment, saved to disk, images shrunk to 1200 px, PDFs as text. \
Read-only toward the mailbox (fetching an attachment writes only to a local folder): act on the returned message ids with gws.";

/// Added when the people graph exists.
const PEOPLE_INSTRUCTIONS: &str = "- people_search: the user's people graph (LinkedIn, Telegram, WhatsApp, mail, \
event guests): a person by name, company, place or the event they met at; warm before cold; how to write \
to them (comms) and their time zone.";

/// Added when the metrics db exists.
const METRICS_INSTRUCTIONS: &str = "- metrics_digest: what moved in the user's product numbers (site traffic, \
stores, retention, search console, mail) on the latest day; metrics_query: a metric's series; hypotheses: \
the analytics-loop's bets with the current value against the baseline; youtube_fresh: fresh videos and \
whether a short took off. Local, read-only; never sum families (traffic is sampled people-days, store is exact).";

/// The metrics tools, over ~/.solo/metrics/metrics.db: only where it exists, only on stdio.
const METRICS_TOOLS: [&str; 4] = [
    "metrics_query",
    "metrics_digest",
    "hypotheses",
    "youtube_fresh",
];

/// The mail tools (solomail's five), served together: only where the index exists, only on stdio.
const MAIL_TOOLS: [&str; 5] = [
    "mail_search",
    "mail_people",
    "mail_graph",
    "mail_inbox",
    "mail_attachment",
];

/// Loads with the session instead of behind tool search (Claude Code's `anthropic/alwaysLoad`):
/// the two that answer "what did we do before", and the brain's entry and write path, which an
/// agent will not go looking for.
fn always_load() -> rmcp::model::MetaObject {
    let mut m = serde_json::Map::new();
    m.insert("anthropic/alwaysLoad".into(), json!(true));
    rmcp::model::MetaObject(m)
}

/// A store opened on first use, behind its own lock: one lock for all four made
/// the portfolio counts wait 190 ms behind a session search (review, 28 Oct 2026).
type Slot<T> = std::sync::Arc<Mutex<Option<T>>>;

#[derive(Clone)]
pub struct Solograph {
    kb: Slot<KnowledgeBase>,
    sessions: Slot<SessionSearch>,
    sources: Slot<SourceIndex>,
    portfolio: Slot<Portfolio>,
    tool_router: ToolRouter<Self>,
}

/// The store in `slot`, opened by `open` the first time, handed to `f`.
fn with<S, T>(
    slot: &Mutex<Option<S>>,
    open: impl FnOnce() -> Result<S>,
    f: impl FnOnce(&mut S) -> Result<T>,
) -> Result<T> {
    let mut guard: MutexGuard<'_, Option<S>> = slot.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        *guard = Some(open()?);
    }
    f(guard.as_mut().expect("opened above"))
}

/// The Claude Code session making a call (`sessions::calling_session`), put in
/// the request by `call_tool`.
#[derive(Clone)]
struct Asking(Option<String>);

/// The client making a call (its `clientInfo.name`), for `capture` to sign with.
#[derive(Clone)]
struct Client(Option<String>);

fn list_result(items: Vec<Value>) -> CallToolResult {
    let mut r = CallToolResult::success(
        items
            .iter()
            .map(|v| ContentBlock::text(v.to_string()))
            .collect(),
    );
    r.structured_content = Some(json!({"result": items}));
    r
}

fn dict_result(v: Value) -> CallToolResult {
    CallToolResult::success(vec![ContentBlock::text(v.to_string())])
}

fn failed(tool: &str, e: anyhow::Error) -> CallToolResult {
    CallToolResult::error(vec![ContentBlock::text(format!(
        "Error executing tool {tool}: {e:#}"
    ))])
}

/// A tool's answer: a list item by item, anything else as one dict.
fn answer(tool: &str, out: Result<Value>) -> CallToolResult {
    match out {
        Ok(Value::Array(items)) => list_result(items),
        Ok(v) => dict_result(v),
        Err(e) => failed(tool, e),
    }
}

/// CODEGRAPH_REGISTRY, else ~/.solo/registry.yaml, when it exists.
fn registry_path() -> Option<PathBuf> {
    match env_path("CODEGRAPH_REGISTRY") {
        Some(p) => p.exists().then_some(p),
        None => Some(home().join(".solo").join("registry.yaml")).filter(|p| p.exists()),
    }
}

impl Solograph {
    pub fn new() -> Self {
        Self::with(true, true)
    }

    /// The server for a transport other machines reach (`mcp-http`): `capture` only
    /// when `write`, and never `mail_search`, since a mailbox is not something to
    /// serve off this machine (decided 4 Dec 2026).
    pub fn remote(write: bool) -> Self {
        Self::with(write, false)
    }

    fn with(write: bool, local: bool) -> Self {
        let mut tool_router = Self::router(
            crate::brain::detect().is_some(),
            write,
            local && solomail::db_path().exists(),
            local && crate::people::db_path().exists(),
        );
        // Product numbers are personal like the mailbox: same rule.
        if !(local && crate::metrics::db_path().exists()) {
            for t in METRICS_TOOLS {
                tool_router.remove_route(t);
            }
        }
        Self {
            kb: Default::default(),
            sessions: Default::default(),
            sources: Default::default(),
            portfolio: Default::default(),
            tool_router,
        }
    }

    /// The tools this KB offers: the brain's two only when it has a `brain:` section,
    /// so a KB without one (another profile, a client's) never lists them; `capture`
    /// only when writes are allowed.
    fn router(brain: bool, write: bool, mail: bool, people: bool) -> ToolRouter<Self> {
        let mut r = Self::tool_router();
        if !brain {
            r.remove_route("brain_start");
        }
        if !brain || !write {
            r.remove_route("capture");
        }
        // Mail only where the index exists, and only on stdio (see `remote`).
        if !mail {
            for t in MAIL_TOOLS {
                r.remove_route(t);
            }
        }
        // The people graph is personal like the mailbox: same rule.
        if !people {
            r.remove_route("people_search");
        }
        r
    }

    /// Every project the registry lists; None when there is no registry.
    fn registry() -> Result<Option<Vec<Value>>> {
        let Some(path) = registry_path() else {
            return Ok(None);
        };
        let data: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(path)?)?;
        let data = crate::yamlval::to_json(&data);
        Ok(Some(
            data["projects"].as_array().cloned().unwrap_or_default(),
        ))
    }

    /// One project: its registry entry, then what the portfolio index knows of it.
    /// The registry matches the name in any case and the index by its exact name,
    /// so the index is asked for the registry's spelling.
    fn project(&self, name: &str) -> Result<Value> {
        let lower = name.to_lowercase();
        let entry = Self::registry()?.into_iter().flatten().find(|p| {
            p["name"]
                .as_str()
                .is_some_and(|n| n.to_lowercase() == lower)
        });
        let exact = entry
            .as_ref()
            .and_then(|e| e["name"].as_str())
            .unwrap_or(name)
            .to_string();
        // No portfolio index yet (nothing scanned) still leaves the registry entry.
        let made_of = self
            .with_portfolio(|p| p.explain(&exact))
            .unwrap_or_else(|e| Err(format!("{e:#}")));
        Ok(match (entry, made_of) {
            (Some(Value::Object(mut e)), Ok(Value::Object(x))) => {
                for (k, v) in x {
                    e.entry(k).or_insert(v);
                }
                Value::Object(e)
            }
            (Some(Value::Object(mut e)), Err(msg)) => {
                e.insert("index".into(), json!(msg));
                Value::Object(e)
            }
            (Some(e), _) => e,
            (None, Ok(x)) => x,
            (None, Err(msg)) => json!({"error": msg}),
        })
    }

    /// All projects with their stacks, the portfolio's counts, and the ten
    /// packages the most projects share.
    fn portfolio_overview(&self) -> Result<Value> {
        let Some(projects) = Self::registry()? else {
            return Ok(
                json!({"error": "Registry not found. Set CODEGRAPH_REGISTRY env var or run: solograph scan"}),
            );
        };
        let projects: Vec<Value> = projects
            .iter()
            .map(|p| {
                let mut o = Map::new();
                o.insert("name".into(), p["name"].clone());
                o.insert(
                    "stacks".into(),
                    p.get("stacks").cloned().unwrap_or(json!([])),
                );
                let day = p["last_commit"].as_str().unwrap_or("");
                o.insert("last_commit".into(), json!(day.get(..10).unwrap_or(day)));
                if let Some(st) = p["status"].as_str().filter(|s| *s != "active") {
                    o.insert("status".into(), json!(st));
                }
                Value::Object(o)
            })
            .collect();
        let (counts, shared) = self
            .with_portfolio(|p| Ok((p.stats()?, p.shared_packages(None)?)))
            .unwrap_or_else(|e| (json!({"error": format!("{e:#}")}), Vec::new()));
        let shared: Vec<Value> = shared
            .iter()
            .take(10)
            .map(|p| json!({"package": p["package"], "source": p["source"], "projects": p["projects"].as_array().map_or(0, Vec::len)}))
            .collect();
        Ok(json!({"projects": projects, "counts": counts, "most_shared_packages": shared}))
    }
}

impl Default for Solograph {
    fn default() -> Self {
        Self::new()
    }
}

#[tool_router]
impl Solograph {
    #[tool(
        annotations(read_only_hint = true, open_world_hint = false),
        description = "Search the user's notes and wiki: markdown files with YAML frontmatter.\n\nBM25 over Russian and English stems; title, then summary and tags, then body, in that\norder of weight. A Russian word also searches the English terms the KB's alias table\nlists, and a typo is respelt. Edits are picked up on every call. `score` is BM25:\nhigher is better, comparable only within one answer.",
        meta = always_load()
    )]
    async fn kb_search(
        &self,
        Parameters(a): Parameters<KbSearchArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let Some(root) = crate::kb::detect_root() else {
            return Ok(dict_result(
                json!({"error": "KB not configured. Set KB_PATH env var."}),
            ));
        };
        let found = with(
            &self.kb,
            || KnowledgeBase::open(&root, None),
            |kb| {
                kb.search(
                    &a.query,
                    a.n_results,
                    a.doc_type.as_deref(),
                    a.expand_graph,
                    a.path.as_deref(),
                )
            },
        );
        Ok(answer("kb_search", found.map(Value::Array)))
    }

    #[tool(
        annotations(read_only_hint = true, open_world_hint = false),
        description = "Search past Claude Code sessions, every prompt and answer: \"how did we do X\",\n\"what did we decide about Y\", a command, path or id used before.\n\nBM25 over Russian and English stems, a typo respelt. Matching is lexical: use the words\nthe conversation would have used, and the other language if nothing comes back. The\nsession you are in is left out. Sessions Claude Code deleted from disk (it keeps 30\ndays) are still here, marked `transcript: deleted`. To read a result further, call again\nwith its `session_id`: the passages of that session that match `query`.",
        meta = always_load()
    )]
    async fn session_search(
        &self,
        Parameters(a): Parameters<SessionSearchArgs>,
        Extension(Asking(asking)): Extension<Asking>,
    ) -> Result<CallToolResult, ErrorData> {
        let found = with(
            &self.sessions,
            || SessionSearch::open(None, None),
            |s| match a.session_id.as_deref() {
                Some(id) => s.read(id, &a.query, a.n_results),
                None => s.search(
                    &a.query,
                    a.n_results,
                    a.project.as_deref(),
                    asking.as_deref(),
                ),
            },
        );
        Ok(answer("session_search", found))
    }

    #[tool(
        annotations(read_only_hint = true, open_world_hint = false),
        description = "Find where something is defined, across every project in the portfolio.\n\nSearches function, class and protocol names by their words: \"montage profile\"\nfinds resolve_montage_profile and MontageProfile. All words rank above some\nwords; an exact name comes first. Returns project, file:line and kind.\nInside one repo, Grep answers more (callers, usages).\n\nmode \"map\": a repo map instead, as text. The files of `project` (its registry name;\nevery project when omitted) ranked by how well their paths and definitions match\n`query` and by how many other files refer to what they define, each with the\n`line: signature` of its top-level definitions and of the methods the query names,\ncut to `budget` tokens. Use it first for \"where is X handled\" or\n\"how is Y laid out\" in a repository you have not read: it stands in for the first\nround of Grep and file listing, then Read the lines it points at. An empty query\ngives the most referred-to files. Use plain search when you know the name and want\nits definition, and Grep for callers and usages."
    )]
    async fn symbol_search(
        &self,
        Parameters(a): Parameters<SymbolSearchArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        match a.mode.as_deref() {
            None | Some("search") => {}
            Some("map") => {
                let map =
                    self.with_portfolio(|p| p.repo_map(&a.query, a.project.as_deref(), a.budget));
                // Text as it is: as a JSON string every line break would cost a token.
                return Ok(match map {
                    Ok(text) => CallToolResult::success(vec![ContentBlock::text(text)]),
                    Err(e) => failed("symbol_search", e),
                });
            }
            Some(other) => {
                return Ok(failed(
                    "symbol_search",
                    anyhow::anyhow!("mode must be \"search\" or \"map\", got \"{other}\""),
                ));
            }
        }
        let found = self.with_portfolio(|p| {
            p.search_symbols(
                &a.query,
                a.n_results,
                a.project.as_deref(),
                a.kind.as_deref(),
            )
        });
        Ok(answer("symbol_search", found.map(Value::Array)))
    }

    #[tool(
        annotations(read_only_hint = true, open_world_hint = false),
        description = "The user's projects. With `name`: that project's registry entry (path, status,\nlast commit) and what it is made of (stack, languages, directory layers, dependencies,\nthe files with the most definitions). With `package`: every project using a package\nmatching it. With neither: all projects with their stacks, portfolio counts, and the\npackages most projects share."
    )]
    async fn project_info(
        &self,
        Parameters(a): Parameters<ProjectInfoArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let out = match (a.name.as_deref(), a.package.as_deref()) {
            (Some(name), _) => self.project(name),
            (None, Some(package)) => self
                .with_portfolio(|p| p.shared_packages(Some(package)))
                .map(Value::Array),
            (None, None) => self.portfolio_overview(),
        };
        Ok(answer("project_info", out))
    }

    #[tool(
        annotations(read_only_hint = true, open_world_hint = false),
        description = "Search indexed external sources: YouTube talks, Telegram, ProductHunt, TrustMRR.\n\nBM25 with Russian and English stems; use the words the content would use. YouTube\nhits are the best transcript chunk per video, with chapter, timecode and a URL that\nopens at that moment. `score` is BM25 (ProductHunt upvotes add up to 15%). With\n`related` instead of a query: videos sharing that video's topics. With neither: the\nsources with their counts and topics."
    )]
    async fn source_search(
        &self,
        Parameters(a): Parameters<SourceSearchArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let source = a.source.as_deref();
        let out = self.with_sources(|s| match (a.query.as_deref(), a.related.as_deref()) {
            (Some(q), _) => s.search(q, source, a.n_results).map(Value::Array),
            (None, Some(video)) => s
                .related_videos(
                    source.unwrap_or("youtube"),
                    &crate::sources::youtube_id(video),
                )
                .map(Value::Array),
            (None, None) => Ok(json!({
                "sources": s.list_sources()?,
                "topics": s.list_tags(source.unwrap_or("youtube"))?,
            })),
        });
        Ok(answer("source_search", out))
    }

    #[tool(
        annotations(read_only_hint = true, open_world_hint = false),
        description = "Search the user's Gmail boxes: a local index, offline, synced by `solograph mail sync`.\n\nWords plus Gmail's operators (from: to: label: in: is:unread has:attachment\nafter:YYYY-MM-DD before: newer_than:7d account:). Words are BM25 over Russian and English\nstems, every word first, any word if that finds nothing; operators alone list the newest.\nEach hit has the Gmail message `id`, `thread_id`, account, date, from, subject, labels and a\nsnippet. With `thread_id` (a thread or message id): the whole thread, bodies included.\nRead-only: to label, archive or reply, pass the ids to gws (batchModify)."
    )]
    async fn mail_search(
        &self,
        Parameters(a): Parameters<MailSearchArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let out = tokio::task::spawn_blocking(move || Self::mail(&a))
            .await
            .unwrap_or_else(|e| Err(anyhow::anyhow!("mail_search panicked: {e}")));
        Ok(answer("mail_search", out))
    }

    #[tool(
        annotations(read_only_hint = true, open_world_hint = false),
        description = "Find a person in the user's people graph (6-crm: LinkedIn, Telegram, WhatsApp, mail, event guest lists), read-only.\n\nEvery query word must appear (case-insensitive, stemmed) in the name, other names, the\none-line `about` (headline, role, location), the place, their companies, or where the user\nknows them from (event names, \"met\", \"intro\", client). Hot first (two-way in 90 days), then\nwarm, then cold; `warmth` filters (warm = hot or warm), `source` keeps one source. Each hit:\nname, slug, about, warmth and why, usual channel, place and time zone, `comms` (how to\nwrite to them: language, ты/вы, tone, length, measured from their chats), `from` (where\nknown from), orgs, identities by kind (linkedin, email, telegram, phone). Before drafting a\nmessage to someone, read their `comms` and `tz`."
    )]
    async fn people_search(
        &self,
        Parameters(a): Parameters<PeopleSearchArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let out = tokio::task::spawn_blocking(move || {
            crate::people::search(
                &crate::people::db_path(),
                &crate::people::Query {
                    text: &a.query,
                    n: a.n_results,
                    source: a.source.as_deref(),
                    warmth: a.warmth.as_deref(),
                },
            )
            .map(Value::Array)
        })
        .await
        .unwrap_or_else(|e| Err(anyhow::anyhow!("people_search panicked: {e}")));
        Ok(answer("people_search", out))
    }

    #[tool(
        annotations(read_only_hint = true, open_world_hint = false),
        description = "Series of the user's product numbers from the local metrics db (daily snapshots of the analytics loop: traffic.<product>.<platform>.*, store.*, retention.*, search.*, mailroom.*, errors.*): per key the first and last value in the window, the delta and the delta %, and the points. Filter by product and/or a SQL LIKE on the key. Never sum families: traffic is sampled and people_* are people-days; store is Apple's exact totals. Every answer ends with how fresh each source is."
    )]
    async fn metrics_query(
        &self,
        Parameters(a): Parameters<MetricsQueryArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let out = tokio::task::spawn_blocking(move || {
            crate::metrics::query(
                &crate::metrics::db_path(),
                a.product.as_deref(),
                a.metric_like.as_deref(),
                a.days.max(1),
            )
        })
        .await
        .unwrap_or_else(|e| Err(anyhow::anyhow!("metrics_query panicked: {e}")));
        Ok(answer("metrics_query", out))
    }

    #[tool(
        annotations(read_only_hint = true, open_world_hint = false),
        description = "What moved in the user's product numbers: every metric whose latest value differs from the mean of the days before by at least min_pct AND min_abs, biggest relative move first (numerators and denominators skipped). Start here for \"what changed\" before reading series. A move of a few percent on small counts is noise, not a finding."
    )]
    async fn metrics_digest(
        &self,
        Parameters(a): Parameters<MetricsDigestArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let out = tokio::task::spawn_blocking(move || {
            crate::metrics::digest(
                &crate::metrics::db_path(),
                a.baseline_days.max(1),
                a.min_pct,
                a.min_abs,
                a.product.as_deref(),
            )
        })
        .await
        .unwrap_or_else(|e| Err(anyhow::anyhow!("metrics_digest panicked: {e}")));
        Ok(answer("metrics_digest", out))
    }

    #[tool(
        annotations(read_only_hint = true, open_world_hint = false),
        description = "The analytics loop's hypotheses (a change, the metric it should move, the direction, the baseline and the deadline), each with the metric's current value. status=due lists open ones past their deadline: their verdict can be read now."
    )]
    async fn hypotheses(
        &self,
        Parameters(a): Parameters<HypothesesArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let out = tokio::task::spawn_blocking(move || {
            let status = match a.status.as_deref() {
                Some("due") => "due",
                Some("all") => "all",
                _ => "open",
            };
            crate::metrics::hypotheses(&crate::metrics::db_path(), status, a.product.as_deref())
        })
        .await
        .unwrap_or_else(|e| Err(anyhow::anyhow!("hypotheses panicked: {e}")));
        Ok(answer("hypotheses", out))
    }

    #[tool(
        annotations(read_only_hint = true, open_world_hint = false),
        description = "Fresh videos on the user's YouTube channels from the live counters (read every 2 h): views, views per hour since the previous reading, age, and for a short the verdict at 24 h: HIT (1000+), ok (300+), flat, early (under 24 h), long (not a short)."
    )]
    async fn youtube_fresh(
        &self,
        Parameters(a): Parameters<YoutubeFreshArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let out = tokio::task::spawn_blocking(move || {
            crate::metrics::youtube_fresh(&crate::metrics::db_path(), a.days.max(1))
        })
        .await
        .unwrap_or_else(|e| Err(anyhow::anyhow!("youtube_fresh panicked: {e}")));
        Ok(answer("youtube_fresh", out))
    }

    #[tool(
        annotations(read_only_hint = true, open_world_hint = false),
        description = "People in the user's mail: how many messages each wrote to the user, how many the user sent them, threads where both wrote, the last date. Filter by part of a name or address. Local index, read-only."
    )]
    async fn mail_people(
        &self,
        Parameters(a): Parameters<solomail::mcp::PeopleArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let out = tokio::task::spawn_blocking(move || {
            solomail::mcp::people(a.filter.as_deref(), a.account.as_deref(), a.n_results)
        })
        .await
        .unwrap_or_else(|e| Err(anyhow::anyhow!("mail_people panicked: {e}")));
        Ok(answer("mail_people", out))
    }

    #[tool(
        annotations(read_only_hint = true, open_world_hint = false),
        description = "The people graph of the user's mail: for a person (address, part of one, or a name), whom they correspond with (messages each way, first and last date) and their first contact (the first message they appear in, who wrote it, who was copied: usually the introduction). With `path_to`: the shortest chain of people between the two, each hop with the message that links it. Local, read-only."
    )]
    async fn mail_graph(
        &self,
        Parameters(a): Parameters<solomail::mcp::GraphArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let out = tokio::task::spawn_blocking(move || {
            solomail::mcp::graph(&a.person, a.path_to.as_deref(), a.n_results)
        })
        .await
        .unwrap_or_else(|e| Err(anyhow::anyhow!("mail_graph panicked: {e}")));
        Ok(answer("mail_graph", out))
    }

    #[tool(
        annotations(
            read_only_hint = false,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = true
        ),
        description = "List a Gmail message's attachments, or fetch one. Without `index` and `name`: a list (index from 1, filename, mime, size). With one: the original is saved to a local folder (never over a different file) and the result gives its `path`, mime and size. An image comes back as ONE image block, a preview of at most 1200 px, plus the original's path; a PDF as its text (about 4000 chars, the rest in `text_path`) and, for pages with no text layer, paths of page previews. `full: true` returns the original image or the whole PDF text. Needs the Gmail token (`solomail login`); the message id comes from mail_search."
    )]
    async fn mail_attachment(
        &self,
        Parameters(a): Parameters<solomail::mcp::AttachmentArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let out = tokio::task::spawn_blocking(move || {
            solomail::attach::run(
                &a.message_id,
                a.index,
                a.name.as_deref(),
                a.account.as_deref(),
                a.out.as_deref().map(std::path::Path::new),
                a.full,
            )
        })
        .await
        .unwrap_or_else(|e| Err(anyhow::anyhow!("mail_attachment panicked: {e}")));
        Ok(match out {
            Ok(o) => CallToolResult::success(solomail::mcp::attachment_blocks(o)),
            Err(e) => CallToolResult::error(vec![ContentBlock::text(format!(
                "Error executing tool mail_attachment: {e:#}"
            ))]),
        })
    }

    #[tool(
        annotations(read_only_hint = true, open_world_hint = false),
        description = "What matters in the user's inbox now, and a plan for the rest: important messages (from people the user writes to, threads they answered, important labels), then groups (promotions, social, notifications, old, senders to unsubscribe from) with a suggested action each. Read-only: to act, the user runs `solomail apply <group> --yes`; ask them first."
    )]
    async fn mail_inbox(
        &self,
        Parameters(a): Parameters<solomail::mcp::InboxArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let out = tokio::task::spawn_blocking(move || solomail::mcp::inbox(a.days))
            .await
            .unwrap_or_else(|e| Err(anyhow::anyhow!("mail_inbox panicked: {e}")));
        Ok(answer("mail_inbox", out))
    }

    #[tool(
        annotations(read_only_hint = true, open_world_hint = false),
        meta = always_load(),
        description = "Start here before work that touches the user's projects, notes, decisions, tasks or\nclients: the map of their shared memory (the brain). What lives where, which tool or\nfile answers what, how to write back, and today's state. One call per session; it is\nshort. Offered only when the knowledge base has a `brain:` section."
    )]
    async fn brain_start(&self) -> Result<CallToolResult, ErrorData> {
        let out = crate::brain::detect()
            .ok_or_else(|| anyhow::anyhow!("no brain: the KB has no `brain:` section"))
            .and_then(|(root, cfg)| crate::brain::start(&root, &cfg));
        Ok(match out {
            Ok((text, header)) => CallToolResult::success(vec![
                ContentBlock::text(text),
                ContentBlock::text(header.to_string()),
            ]),
            Err(e) => failed("brain_start", e),
        })
    }

    #[tool(
        annotations(
            read_only_hint = false,
            destructive_hint = false,
            idempotent_hint = false,
            open_world_hint = false
        ),
        meta = always_load(),
        description = "Write a note into the user's shared memory (the brain), so later sessions and other\nagents find it: a decision with its reason, a finding, a handoff to another agent, an\nidea. Append-only: one new file in the inbox, never an edit of an existing one, signed\nwith the client that wrote it. One subject per note; kb_search finds it at once."
    )]
    async fn capture(
        &self,
        Parameters(a): Parameters<CaptureArgs>,
        Extension(Client(client)): Extension<Client>,
    ) -> Result<CallToolResult, ErrorData> {
        let note = crate::brain::Note {
            title: &a.title,
            text: &a.text,
            tags: &a.tags,
            kind: a.kind.as_deref().unwrap_or(""),
            client: client.as_deref(),
            topic: a.topic.as_deref(),
        };
        let out = crate::brain::detect()
            .ok_or_else(|| anyhow::anyhow!("no brain: the KB has no `brain:` section"))
            .and_then(|(root, cfg)| {
                crate::brain::capture(&root, &cfg, &note, chrono::Local::now())
            });
        Ok(answer("capture", out))
    }
}

impl Solograph {
    fn mail(a: &MailSearchArgs) -> Result<Value> {
        solomail::mcp::search(
            &a.query,
            a.account.as_deref(),
            a.thread_id.as_deref(),
            a.n_results,
        )
    }

    fn with_portfolio<T>(&self, f: impl FnOnce(&mut Portfolio) -> Result<T>) -> Result<T> {
        with(&self.portfolio, || Portfolio::open(None), f)
    }

    fn with_sources<T>(&self, f: impl FnOnce(&SourceIndex) -> Result<T>) -> Result<T> {
        with(&self.sources, || SourceIndex::open(None), |s| f(s))
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for Solograph {
    /// Every tool call goes through here, so the usage log sees all of them.
    async fn call_tool(
        &self,
        request: rmcp::model::CallToolRequestParams,
        mut context: rmcp::service::RequestContext<rmcp::RoleServer>,
    ) -> Result<rmcp::model::CallToolResponse, ErrorData> {
        let started = std::time::Instant::now();
        let (name, args) = (request.name.to_string(), request.arguments.clone());
        // Clients on the stateless protocol (Claude Code since 2.1.3xx) send no
        // initialize: their name rides in each request's _meta, which this reads first.
        let client = context.client_info().map(|i| i.name);
        // Once per call, for the tool and the log alike: it changes under a
        // running server (`/clear`, another session in the same project).
        let asking = crate::sessions::calling_session();
        context.extensions.insert(Asking(asking.clone()));
        context.extensions.insert(Client(client.clone()));
        // A capture's text is already in its file; the log keeps only its length.
        let args = match (name.as_str(), args) {
            ("capture", Some(mut a)) => {
                if let Some(t) = a.get("text").and_then(Value::as_str) {
                    let n = t.chars().count();
                    a.insert("text".into(), json!(format!("<{n} chars>")));
                }
                Some(a)
            }
            (_, a) => a,
        };
        let tcc = rmcp::handler::server::tool::ToolCallContext::new(self, request, context);
        let out = self.tool_router.call(tcc).await;
        let result = match &out {
            Ok(rmcp::model::CallToolResponse::Complete(r)) => Some(r),
            _ => None,
        };
        crate::usage::record_tool(
            &name,
            args.as_ref(),
            result,
            started.elapsed(),
            client.as_deref(),
            asking.as_deref(),
        );
        out
    }

    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new("solograph", env!("CARGO_PKG_VERSION")))
            .with_instructions({
                let mut text = INSTRUCTIONS.to_string();
                if self.tool_router.has_route("mail_search") {
                    text = format!("{text}\n{MAIL_INSTRUCTIONS}");
                }
                if self.tool_router.has_route("metrics_digest") {
                    text = format!("{text}\n{METRICS_INSTRUCTIONS}");
                }
                if self.tool_router.has_route("people_search") {
                    text = format!("{text}\n{PEOPLE_INSTRUCTIONS}");
                }
                if crate::brain::detect().is_some() {
                    text = format!("{text}\n{BRAIN_INSTRUCTIONS}");
                }
                text
            })
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{KbSearchArgs, ProjectInfoArgs, Solograph, SymbolSearchArgs};

    fn tools(brain: bool, write: bool) -> Vec<String> {
        let mut t: Vec<String> = Solograph::router(brain, write, false, false)
            .list_all()
            .into_iter()
            .map(|t| t.name.to_string())
            .collect();
        t.sort();
        t
    }

    #[test]
    fn capture_is_offered_only_with_a_brain_and_writes_allowed() {
        let has = |b, w, name: &str| tools(b, w).iter().any(|t| t == name);
        assert!(has(true, true, "capture") && has(true, true, "brain_start"));
        assert!(
            !has(true, false, "capture"),
            "read-only (mcp-http default) never writes"
        );
        assert!(has(true, false, "brain_start") && has(true, false, "kb_search"));
        assert!(!has(false, true, "capture") && !has(false, true, "brain_start"));
    }

    /// What a client cannot rely on in `tools`: a tool with no annotations (the spec
    /// then reads it as destructive, and some clients prompt only on an explicit
    /// `destructiveHint: true`), no `readOnlyHint`, or a writer without an explicit
    /// `destructiveHint`.
    fn annotation_gaps(tools: &[rmcp::model::Tool]) -> Vec<String> {
        tools
            .iter()
            .filter_map(|t| {
                let gap = match &t.annotations {
                    None => "no annotations",
                    Some(a) if a.read_only_hint.is_none() => "no readOnlyHint",
                    Some(a) if a.read_only_hint == Some(false) && a.destructive_hint.is_none() => {
                        "writes but no explicit destructiveHint"
                    }
                    Some(a) if a.open_world_hint.is_none() => "no openWorldHint",
                    Some(_) => return None,
                };
                Some(format!("{}: {gap}", t.name))
            })
            .collect()
    }

    #[test]
    fn every_served_tool_is_annotated() {
        // Everything on: the same list tools/list returns on stdio with a brain and mail.
        let served = Solograph::router(true, true, true, true).list_all();
        assert_eq!(served.len(), 17, "a new tool: annotate it, then bump this");
        let gaps = annotation_gaps(&served);
        assert!(gaps.is_empty(), "{gaps:#?}");
    }

    #[test]
    fn annotation_gaps_sees_a_missing_or_partial_annotation() {
        use rmcp::model::{Tool, ToolAnnotations};
        let schema = std::sync::Arc::new(serde_json::Map::new());
        let tool = |name: &'static str, a: Option<ToolAnnotations>| {
            let t = Tool::new(name, "", schema.clone());
            match a {
                Some(a) => t.with_annotations(a),
                None => t,
            }
        };
        let read = ToolAnnotations::new().read_only(true).open_world(false);
        let writer = ToolAnnotations::new().read_only(false).open_world(false);
        let gaps = annotation_gaps(&[
            tool("bare", None),
            tool("writer", Some(writer.clone())),
            tool("reader", Some(read)),
            tool("safe_writer", Some(writer.destructive(false))),
        ]);
        assert_eq!(
            gaps,
            [
                "bare: no annotations",
                "writer: writes but no explicit destructiveHint"
            ]
        );
    }

    #[test]
    fn mail_is_offered_on_stdio_only() {
        let has = |r: rmcp::handler::server::router::tool::ToolRouter<Solograph>| {
            r.has_route("mail_search")
        };
        assert!(has(Solograph::router(false, true, true, true)));
        assert!(!has(Solograph::router(false, true, false, false)));
        let names = |r: rmcp::handler::server::router::tool::ToolRouter<Solograph>| {
            r.list_all()
                .into_iter()
                .map(|t| t.name.to_string())
                .collect::<Vec<_>>()
        };
        let with = names(Solograph::router(false, true, true, true));
        let without = names(Solograph::router(false, true, false, false));
        for t in super::MAIL_TOOLS {
            assert!(with.iter().any(|n| n == t), "{t} served with the index");
            assert!(!without.iter().any(|n| n == t), "{t} hidden without it");
        }
        for write in [true, false] {
            let remote = Solograph::remote(write).tool_router;
            for t in super::MAIL_TOOLS
                .iter()
                .chain(&["people_search"])
                .chain(&super::METRICS_TOOLS)
            {
                assert!(
                    !remote.has_route(t),
                    "mcp-http never serves {t}, whatever SOLOGRAPH_MCP_WRITE says"
                );
            }
        }
    }

    #[test]
    fn strings_for_numbers_and_flags_and_empty_filters_are_understood() {
        let a: KbSearchArgs = serde_json::from_value(
            json!({"query": "x", "n_results": "10", "expand_graph": "true", "path": "", "doc_type": null}),
        )
        .unwrap();
        assert_eq!(
            (a.n_results, a.expand_graph, a.path, a.doc_type),
            (10, true, None, None)
        );
        let s: SymbolSearchArgs =
            serde_json::from_value(json!({"query": "x", "project": "", "kind": " "})).unwrap();
        assert_eq!((s.project, s.kind, s.n_results), (None, None, 20));
        assert_eq!(
            (s.mode, s.budget),
            (None, crate::portfolio::map::DEFAULT_BUDGET)
        );
        let m: SymbolSearchArgs =
            serde_json::from_value(json!({"query": "", "mode": "map", "budget": "800"})).unwrap();
        assert_eq!((m.mode.as_deref(), m.budget), (Some("map"), 800));
        let p: ProjectInfoArgs =
            serde_json::from_value(json!({"package": "", "name": null})).unwrap();
        assert_eq!((p.package, p.name), (None, None));
        assert!(
            serde_json::from_value::<KbSearchArgs>(json!({"query": "x", "n_results": "ten"}))
                .is_err()
        );
    }
}
