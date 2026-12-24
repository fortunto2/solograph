//! The read commands: what the Python CLI answered until 0.9, now from the same
//! code the MCP server runs, so the two cannot drift. Human-readable by default,
//! `--json` for the exact value the matching MCP tool returns.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde_json::Value;

use crate::kb::KnowledgeBase;
use crate::portfolio::Portfolio;
use crate::portfolio::queries::DupesQuery;
use crate::sessions::SessionSearch;
use crate::sources::SourceIndex;

/// Options that take a value, by canonical name, with their spellings.
const VALUED: &[(&str, &[&str])] = &[
    ("project", &["-p", "--project"]),
    ("kind", &["-k", "--kind"]),
    ("limit", &["-n", "--limit"]),
    ("source", &["-s", "--source"]),
    ("type", &["--type"]),
    ("min", &["--min"]),
    ("show", &["--show"]),
    ("port", &["--port"]),
    ("kb-path", &["--kb-path"]),
    ("path", &["--path"]),
    ("page", &["--page"]),
    ("session", &["--session"]),
    ("db-path", &["--db-path"]),
    ("registry", &["-r", "--registry"]),
    ("claude-dir", &["--claude-dir"]),
    ("scope", &["--scope"]),
    ("only", &["--only"]),
    ("days", &["--days"]),
    ("budget", &["--budget"]),
];
/// Switches. `--deep` and `--incremental` are accepted and ignored: post-commit
/// hooks installed in client repos still pass them.
const SWITCHES: &[(&str, &[&str])] = &[
    ("json", &["--json"]),
    ("graph", &["--graph"]),
    ("deep", &["--deep"]),
    ("incremental", &["-i", "--incremental"]),
    ("list", &["--list"]),
    ("hook", &["--hook"]),
    ("check", &["--check"]),
    ("pages", &["--pages"]),
    ("map", &["--map"]),
];

pub struct Args {
    pub pos: Vec<String>,
    vals: HashMap<&'static str, String>,
    switches: HashSet<&'static str>,
}

impl Args {
    pub fn parse(raw: &[String]) -> Result<Self> {
        let mut a = Self {
            pos: Vec::new(),
            vals: HashMap::new(),
            switches: HashSet::new(),
        };
        let mut it = raw.iter();
        while let Some(arg) = it.next() {
            // Everything after `--` is the query, so it may start with a dash.
            if arg == "--" {
                a.pos.extend(it.by_ref().cloned());
                break;
            }
            if let Some((name, _)) = VALUED.iter().find(|(_, s)| s.contains(&arg.as_str())) {
                let v = it.next().with_context(|| format!("{arg} needs a value"))?;
                a.vals.insert(name, v.clone());
            } else if let Some((name, _)) = SWITCHES.iter().find(|(_, s)| s.contains(&arg.as_str()))
            {
                a.switches.insert(name);
            } else if arg.starts_with('-') && arg.len() > 1 {
                bail!("unknown option: {arg}");
            } else {
                a.pos.push(arg.clone());
            }
        }
        Ok(a)
    }

    pub fn val(&self, name: &str) -> Option<&str> {
        self.vals.get(name).map(String::as_str)
    }

    pub fn path(&self, name: &str) -> Option<PathBuf> {
        self.val(name).map(PathBuf::from)
    }

    pub fn on(&self, name: &str) -> bool {
        self.switches.contains(name)
    }

    pub fn num(&self, name: &str, default: usize) -> Result<usize> {
        self.val(name).map_or(Ok(default), |v| {
            v.parse()
                .with_context(|| format!("--{name} must be a number, got {v}"))
        })
    }

    fn json(&self) -> bool {
        self.switches.contains("json")
    }

    /// Every positional word from `i` on, as one query: `symbols montage profile`
    /// used to search "montage" alone (review, 28 Oct 2026).
    pub fn words(&self, i: usize, what: &str) -> Result<String> {
        self.arg(i, what)?;
        Ok(self.pos[i..].join(" "))
    }

    pub fn arg(&self, i: usize, what: &str) -> Result<&str> {
        self.pos
            .get(i)
            .map(String::as_str)
            .with_context(|| format!("missing {what}"))
    }
}

fn pretty(v: &Value) -> String {
    serde_json::to_string_pretty(v).unwrap_or_else(|_| v.to_string())
}

fn s<'a>(v: &'a Value, k: &str) -> &'a str {
    v.get(k).and_then(Value::as_str).unwrap_or("")
}

fn clip(text: &str, n: usize) -> String {
    text.chars().take(n).collect()
}

fn portfolio(a: &Args) -> Result<Portfolio> {
    Portfolio::open(a.path("db-path").as_deref())
}

/// `solograph <command> …` for the read commands; None when `cmd` is not one.
pub fn run(cmd: &str, raw: &[String]) -> Option<Result<()>> {
    let a = match Args::parse(raw) {
        Ok(a) => a,
        Err(e) => return Some(Err(e)),
    };
    Some(match cmd {
        "symbols" => symbols(&a),
        "sessions" => sessions(&a),
        "explain" => explain(&a),
        "stats" => stats(&a),
        "shared" => shared(&a),
        "deps" => deps(&a),
        "dupes" => dupes(&a),
        "kb" => kb(&a),
        "kb-graph" => kb_graph(&a),
        "kb-hint" => kb_hint(&a),
        "hook" => hook(&a),
        "sources" => sources(&a),
        "usage" => usage(&a),
        _ => return None,
    })
}

fn symbols(a: &Args) -> Result<()> {
    if a.on("map") {
        // The text the MCP tool returns in `mode: "map"`; no query: the central files.
        print!(
            "{}",
            portfolio(a)?.repo_map(
                &a.pos.join(" "),
                a.val("project"),
                a.num("budget", crate::portfolio::map::DEFAULT_BUDGET)?,
            )?
        );
        return Ok(());
    }
    let hits = portfolio(a)?.search_symbols(
        &a.words(0, "query")?,
        a.num("limit", 20)?,
        a.val("project"),
        a.val("kind"),
    )?;
    if a.json() {
        println!("{}", pretty(&Value::Array(hits)));
    } else if hits.is_empty() {
        println!("No definitions found.");
    } else {
        for h in &hits {
            println!(
                "  {:40} {:9} {}  {}:{}",
                s(h, "name"),
                s(h, "kind"),
                s(h, "project"),
                s(h, "file"),
                h["line"]
            );
        }
    }
    Ok(())
}

fn sessions(a: &Args) -> Result<()> {
    let root = a.path("claude-dir");
    let mut idx = SessionSearch::open(None, root.as_deref())?;
    if let Some(id) = a.val("session") {
        let out = idx.read(id, &a.words(0, "query")?, a.num("limit", 5)?)?;
        if a.json() {
            println!("{}", pretty(&out));
        } else {
            println!("{}  {}", s(&out, "session_id"), s(&out, "title"));
            for p in out["passages"].as_array().into_iter().flatten() {
                println!("\n[part {}]\n{}", p["part"], s(p, "text"));
            }
        }
        return Ok(());
    }
    let out = idx.search(
        &a.words(0, "query")?,
        a.num("limit", 5)?,
        a.val("project"),
        crate::sessions::calling_session(false).as_deref(),
    )?;
    if a.json() {
        println!("{}", pretty(&out));
        return Ok(());
    }
    let results = out["results"].as_array().cloned().unwrap_or_default();
    if results.is_empty() {
        println!("No sessions found. ({})", s(&out["coverage"], "status"));
        return Ok(());
    }
    for (i, r) in results.iter().enumerate() {
        let date = clip(s(r, "started_at"), 10);
        println!(
            "{}. [{}] {}  score {}  {}",
            i + 1,
            s(r, "project"),
            if date.is_empty() { "?".into() } else { date },
            r["score"],
            clip(s(r, "title"), 80)
        );
        let how = r
            .get("resume")
            .or_else(|| r.get("transcript"))
            .and_then(Value::as_str);
        println!("   {}", how.unwrap_or(""));
        println!("   {}\n", clip(&s(r, "snippet").replace('\n', " "), 160));
    }
    Ok(())
}

fn explain(a: &Args) -> Result<()> {
    let project = a.arg(0, "project name")?;
    let v = match portfolio(a)?.explain(project)? {
        Ok(v) => v,
        Err(msg) if a.json() => serde_json::json!({ "error": msg }),
        Err(msg) => bail!(msg),
    };
    if a.json() {
        println!("{}", pretty(&v));
        return Ok(());
    }
    let c = &v["counts"];
    println!("{} — {}", s(&v, "name"), s(&v, "stack"));
    if !s(&v, "description").is_empty() {
        println!("{}", s(&v, "description"));
    }
    println!(
        "{} files | {} symbols | {} packages",
        c["files"], c["symbols"], c["packages"]
    );
    let rows = |k: &str| v[k].as_array().cloned().unwrap_or_default();
    let section = |title: &str, items: Vec<String>| {
        if !items.is_empty() {
            println!("\n{title}");
            for i in items {
                println!("  {i}");
            }
        }
    };
    let cell = |r: &Value, i: usize| r[i].as_str().map_or_else(|| r[i].to_string(), String::from);
    section(
        "Languages",
        rows("languages")
            .iter()
            .map(|r| format!("{:<14} {:>6} files {:>10} lines", cell(r, 0), r[1], r[2]))
            .collect(),
    );
    section(
        "Layers",
        rows("layers")
            .iter()
            .map(|r| format!("{:<40} {:>5} files {:>6} symbols", cell(r, 0), r[1], r[2]))
            .collect(),
    );
    section(
        "Key patterns",
        rows("patterns")
            .iter()
            .map(|p| p.as_str().unwrap_or("").to_string())
            .collect(),
    );
    let deps: Vec<String> = rows("dependencies")
        .iter()
        .map(|r| format!("{} ({})", cell(r, 0), cell(r, 1)))
        .collect();
    if !deps.is_empty() {
        println!("\nTop dependencies\n  {}", deps.join(", "));
    }
    section(
        "Most definitions",
        rows("largest_files")
            .iter()
            .map(|r| format!("{} — {} symbols", cell(r, 0), r[1]))
            .collect(),
    );
    Ok(())
}

fn stats(a: &Args) -> Result<()> {
    let v = portfolio(a)?.stats()?;
    if a.json() {
        println!("{}", pretty(&v));
        return Ok(());
    }
    println!("Solograph portfolio");
    for (k, val) in v.as_object().into_iter().flatten() {
        match val.as_object() {
            Some(inner) => {
                for (ik, iv) in inner {
                    println!("  {:<28} {:>8}", format!("{k}: {ik}"), iv);
                }
            }
            None => println!("  {k:<28} {val:>8}"),
        }
    }
    Ok(())
}

fn shared(a: &Args) -> Result<()> {
    let rows = portfolio(a)?.shared_packages(a.pos.first().map(String::as_str))?;
    if a.json() {
        println!("{}", pretty(&Value::Array(rows)));
    } else if rows.is_empty() {
        println!("No shared packages found");
    } else {
        for r in &rows {
            let projects: Vec<&str> = r["projects"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .collect();
            println!(
                "  {:32} {:7} {}",
                s(r, "package"),
                s(r, "source"),
                projects.join(", ")
            );
        }
    }
    Ok(())
}

fn deps(a: &Args) -> Result<()> {
    let project = a.arg(0, "project name")?;
    let rows = portfolio(a)?.dependencies(project)?;
    if a.json() {
        println!("{}", pretty(&Value::Array(rows)));
    } else if rows.is_empty() {
        println!("No dependencies found for {project}");
    } else {
        println!("\nDependencies of {project} ({}):\n", rows.len());
        for d in &rows {
            let ver = s(d, "version");
            let ver = if ver.is_empty() {
                String::new()
            } else {
                format!(" v{ver}")
            };
            println!("  [{}] {}{ver}", s(d, "source"), s(d, "name"));
        }
    }
    Ok(())
}

fn dupes(a: &Args) -> Result<()> {
    let rows = portfolio(a)?.dupes(&DupesQuery {
        matching: a.pos.first().map(String::as_str),
        project: a.val("project"),
        min: a.num("min", 3)?,
        limit: a.num("limit", 20)?,
    })?;
    if a.json() {
        println!("{}", pretty(&Value::Array(rows)));
        return Ok(());
    }
    let show = a.num("show", 5)?;
    for r in &rows {
        let repos = r["repos"].as_i64().unwrap_or(0);
        println!(
            "{:>3}× {}  ({}, {repos} repo{})",
            r["count"],
            s(r, "name"),
            s(r, "kind"),
            if repos > 1 { "s" } else { "" }
        );
        for p in r["places"].as_array().into_iter().flatten().take(show) {
            println!("       {}", p.as_str().unwrap_or(""));
        }
    }
    Ok(())
}

fn kb_open(a: &Args) -> Result<KnowledgeBase> {
    KnowledgeBase::open(&crate::kb::root_or_cwd(a.path("kb-path"))?, None)
}

fn kb(a: &Args) -> Result<()> {
    a.arg(0, "query")?;
    let mut kb = kb_open(a)?;
    // --pages: the KB's wiki folder, so a caller need not know where it is.
    let path = match a.val("path") {
        Some(p) => Some(p.to_string()),
        None => a.on("pages").then(|| kb.config.pages.clone()),
    };
    let hits = kb.search(
        &a.pos.join(" "),
        a.num("limit", 5)?,
        a.val("type"),
        a.on("graph"),
        path.as_deref(),
    )?;
    if a.json() {
        println!("{}", pretty(&Value::Array(hits)));
    } else if hits.is_empty() {
        println!("No results found.");
    } else {
        for h in &hits {
            let score = h["score"]
                .as_f64()
                .map_or_else(String::new, |x| format!("{x:6.2}"));
            println!("{score:>6}  {}  — {}", s(h, "file"), s(h, "title"));
            let snip = s(h, "snippet").replace('\n', " ");
            if !snip.is_empty() {
                println!("        {}", clip(&snip, 140));
            }
        }
    }
    Ok(())
}

/// The wikilink graph. Plain output keeps the markers the wiki's pre-commit hooks
/// grep for: `[orphan]`, `[broken]`, `[missing]`.
fn kb_graph(a: &Args) -> Result<()> {
    let mut kb = kb_open(a)?;
    // The wiki by default; --path "" for the whole KB.
    let scope = a
        .val("path")
        .map_or_else(|| kb.config.pages.clone(), String::from);
    let g = kb.graph()?;
    let r = g.report(Some(&scope), a.val("page"), a.num("limit", 15)?);
    if a.on("check") {
        return graph_check(&r);
    }
    if a.json() {
        println!("{}", pretty(&r));
        return Ok(());
    }
    println!(
        "{} pages, {} links (scope: {})",
        r["pages"],
        r["links"],
        s(&r, "scope")
    );
    for (title, key, n) in [
        ("Most linked-TO pages (hubs):", "hubs", "in"),
        ("Most links FROM (connectors):", "connectors", "out"),
    ] {
        println!("\n{title}");
        for h in r[key].as_array().into_iter().flatten() {
            println!("  {:3}  {}", h[n], s(h, "page"));
        }
    }
    println!("\nOrphan pages (not linked from any other page, catalog included):");
    for o in r["orphans"].as_array().into_iter().flatten() {
        println!("  [orphan] {}", o.as_str().unwrap_or(""));
    }
    println!("\nBroken wikilinks:");
    for b in r["broken"].as_array().into_iter().flatten() {
        println!("  [broken] [[{}]] in {}", s(b, "link"), s(b, "from"));
    }
    println!("\nPages not in index.md:");
    for m in r["not_in_index"].as_array().into_iter().flatten() {
        println!("  [missing] {}", m.as_str().unwrap_or(""));
    }
    println!("\nTop tags:");
    for t in r["tags"].as_array().into_iter().flatten() {
        println!("  {:3}  {}", t["count"], s(t, "tag"));
    }
    if let Some(p) = r.get("page") {
        println!("\n{}:", s(p, "id"));
        for b in p["backlinks"].as_array().into_iter().flatten() {
            println!("  ← {}", b.as_str().unwrap_or(""));
        }
        for l in p["links"].as_array().into_iter().flatten() {
            println!("  → {}", l.as_str().unwrap_or(""));
        }
    }
    Ok(())
}

/// `solograph hook`: registered for SessionStart and UserPromptSubmit. The wiki hint on
/// prompts when a KB is configured, and the project map once per session (see hook.rs).
/// Silent with exit 0 on any failure.
fn hook(a: &Args) -> Result<()> {
    let started = std::time::Instant::now();
    let Ok(v) = serde_json::from_reader::<_, Value>(std::io::stdin().lock()) else {
        return Ok(());
    };
    let event = s(&v, "hook_event_name").to_string();
    let prompt = s(&v, "prompt").to_string();
    let session = s(&v, "session_id").to_string();
    let cwd = std::path::PathBuf::from(s(&v, "cwd"));
    let mut parts = Vec::new();
    if event == "UserPromptSubmit"
        && (a.path("kb-path").is_some() || crate::paths::env_path("KB_PATH").is_some())
    {
        let h = hint_text(a, &prompt, &session).unwrap_or_default();
        let gate = gate_score(a, &prompt);
        crate::usage::record_hint(&session, &h.pages, gate, started.elapsed());
        parts.push(context(h.text, gate));
    }
    let state = crate::kb::hint::state_dir();
    if let Ok(Some(map)) = crate::hook::map_for(
        a.path("db-path").as_deref(),
        &cwd,
        &event,
        &prompt,
        &session,
        &state,
    ) {
        crate::usage::record_map(&session, &cwd, map.chars().count(), started.elapsed());
        parts.push(map);
    }
    if let Some(out) = crate::hook::output(&event, &parts) {
        println!("{out}");
    }
    Ok(())
}

fn kb_hint(a: &Args) -> Result<()> {
    if a.on("hook") {
        // Registered as the UserPromptSubmit hook itself: the payload comes on stdin,
        // the hint goes back as additionalContext, and any failure is silence with
        // exit 0, because a broken hint must never break a prompt.
        let started = std::time::Instant::now();
        let (session, hint, gate) = match hook_payload() {
            Ok((prompt, session)) => {
                let h = hint_text(a, &prompt, &session).unwrap_or_default();
                let g = gate_score(a, &prompt);
                (session, h, g)
            }
            Err(_) => (String::new(), Default::default(), None),
        };
        crate::usage::record_hint(&session, &hint.pages, gate, started.elapsed());
        let text = context(hint.text, gate);
        if !text.is_empty() {
            let out = serde_json::json!({"hookSpecificOutput": {
                "hookEventName": "UserPromptSubmit",
                "additionalContext": text,
            }});
            println!("{out}");
        }
        return Ok(());
    }
    let prompt = a.pos.join(" ");
    let hint = hint_text(a, &prompt, a.val("session").unwrap_or(""))?;
    let text = context(hint.text, gate_score(a, &prompt));
    if !text.is_empty() {
        println!("{text}");
    }
    Ok(())
}

/// The page hint, then the memory nudge when the gate opened.
fn context(hint: String, gate: Option<(f64, bool)>) -> String {
    let mut parts: Vec<String> = Vec::new();
    if !hint.is_empty() {
        parts.push(hint);
    }
    if let Some((p, true)) = gate {
        parts.push(crate::kb::memgate::nudge(p));
    }
    parts.join("\n\n")
}

/// The memory gate's score for a prompt and whether it opens, when the KB has a gate and
/// the prompt is a sentence (a slash command or a two-word "да, делай" never needs one).
fn gate_score(a: &Args, prompt: &str) -> Option<(f64, bool)> {
    let p = prompt.trim();
    if p.starts_with('/') || p.starts_with('<') || p.split_whitespace().count() < 3 {
        return None;
    }
    let root = crate::kb::root_or_cwd(a.path("kb-path")).ok()?;
    let file = crate::kb::Config::load(&root).ok()?.memory_gate?;
    let gate = crate::kb::memgate::MemoryGate::load(&root.join(file)).ok()?;
    let s = gate.score(p);
    Some((s, s >= gate.threshold))
}

/// Only the problems, one per line, and a failing exit when there are any: the
/// pre-commit gate reads the exit code, not the wording.
fn graph_check(r: &Value) -> Result<()> {
    // Zero scope is never a pass: a typo in --path or `pages:` checked nothing.
    if r["pages"].as_u64() == Some(0) {
        bail!(
            "no wiki pages under '{}': nothing was checked",
            s(r, "scope")
        );
    }
    let list = |k: &str| r[k].as_array().cloned().unwrap_or_default();
    let mut problems: Vec<String> = Vec::new();
    for o in list("orphans") {
        problems.push(format!("[orphan] {}", o.as_str().unwrap_or("")));
    }
    for b in list("broken") {
        problems.push(format!(
            "[broken] [[{}]] in {}",
            s(&b, "link"),
            s(&b, "from")
        ));
    }
    for m in list("not_in_index") {
        problems.push(format!(
            "[missing] {} (not in index.md)",
            m.as_str().unwrap_or("")
        ));
    }
    for p in &problems {
        println!("  {p}");
    }
    if problems.is_empty() {
        Ok(())
    } else {
        bail!("{} wiki problem(s)", problems.len())
    }
}

fn hook_payload() -> Result<(String, String)> {
    let v: Value = serde_json::from_reader(std::io::stdin().lock())?;
    let session = match &v["session_id"] {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    };
    Ok((v["prompt"].as_str().unwrap_or("").to_string(), session))
}

fn hint_text(a: &Args, prompt: &str, session: &str) -> Result<crate::kb::hint::Hint> {
    let root = crate::kb::root_or_cwd(a.path("kb-path"))?;
    if !root.join(crate::kb::Config::load(&root)?.pages).is_dir() {
        return Ok(Default::default());
    }
    let mut kb = KnowledgeBase::open(&root, None)?;
    crate::kb::hint::hint(&mut kb, prompt, session, &crate::kb::hint::state_dir())
}

/// What the usage log says over the last `--days` (14): calls per tool, what found
/// nothing, the slowest calls, how often the hook pointed somewhere.
fn usage(a: &Args) -> Result<()> {
    let u = |v: &Value| v.as_u64().unwrap_or(0);
    let dir = crate::usage::location();
    let claude = crate::sessions::claude_dir();
    let turns = |session: &str, since: i64| {
        crate::usage::useful::transcript(&claude, session)
            .and_then(|p| crate::usage::useful::Turns::read(&p, since))
    };
    let lines = crate::usage::read(&dir, a.num("days", 14)? as i64);
    let mut r = crate::usage::report(&lines);
    r["useful"] = crate::usage::useful::report(&lines, &turns);
    if a.json() {
        println!("{}", pretty(&r));
        return Ok(());
    }
    println!(
        "{} lines in {} (last {} days)",
        r["lines"],
        dir.display(),
        a.num("days", 14)?
    );
    print_useful(&r["useful"]);
    println!("\n  calls  median     p95  chars   empty  errors  tool");
    for t in r["tools"].as_array().into_iter().flatten() {
        println!(
            "  {:5}  {:4} ms  {:4} ms  {:5}  {:6}  {:6}  {}",
            u(&t["calls"]),
            u(&t["median_ms"]),
            u(&t["p95_ms"]),
            u(&t["median_chars"]),
            u(&t["empty"]),
            u(&t["errors"]),
            s(t, "tool")
        );
    }
    println!(
        "\nPrompt hook: pointed at a page {} times and nudged to look up memory {} times in {} prompts",
        u(&r["hook"]["pointed"]),
        u(&r["hook"]["nudged"]),
        u(&r["hook"]["runs"])
    );
    println!("\nFound nothing (newest first):");
    for e in r["found_nothing"].as_array().into_iter().flatten() {
        println!(
            "  {}  {:15} {}",
            &s(e, "ts")[..10.min(s(e, "ts").len())],
            s(e, "tool"),
            s(e, "query")
        );
    }
    println!("\nSlowest:");
    for e in r["slowest"].as_array().into_iter().flatten() {
        println!(
            "  {:6} ms  {:15} {}",
            u(&e["ms"]),
            s(e, "tool"),
            s(e, "query")
        );
    }
    println!("\nBy project:");
    for p in r["projects"].as_array().into_iter().flatten() {
        println!("  {:5}  {}", u(&p["calls"]), s(p, "project"));
    }
    Ok(())
}

/// The five numbers first: they are what a change to solograph should move.
fn print_useful(f: &Value) {
    let u = |k: &str| f[k].as_u64().unwrap_or(0);
    let pct = |a: u64, b: u64| {
        (a * 100)
            .checked_div(b)
            .map_or_else(|| "-".to_string(), |p| format!("{p}%"))
    };
    let retry = format!(
        "searches were asked again within {} minutes",
        crate::usage::useful::RETRY_SECS / 60
    );
    println!("\nUseful (calls from Claude Code sessions; scripts and evals are left out):");
    for (label, of, all, what) in [
        ("reach", "searched", "sessions", "sessions searched"),
        (
            "hints",
            "followed",
            "hinted",
            "pointers and nudges were followed by a call in the same turn",
        ),
        ("found", "found", "searches", "searches returned something"),
        (
            "opened",
            "opened",
            "checked",
            "of those, in transcripts still on disk, led to opening a result",
        ),
        ("retried", "retried", "searches", &retry),
        (
            "re-asked",
            "rephrased",
            "searches",
            "of them, the next search on the same question (shared word or Russian to English)",
        ),
    ] {
        println!(
            "  {label:8} {} of {} {what} ({})",
            u(of),
            u(all),
            pct(u(of), u(all))
        );
    }
    println!("  errors   {}", u("errors"));
}

fn sources(a: &Args) -> Result<()> {
    let idx = SourceIndex::open(None)?;
    let sub = a.arg(0, "sources command: search, list, tags or related")?;
    let source = a.val("source");
    let out = match sub {
        "search" => Value::Array(idx.search(&a.words(1, "query")?, source, a.num("limit", 5)?)?),
        "list" => Value::Array(idx.list_sources()?),
        "tags" => Value::Array(idx.list_tags(source.unwrap_or("youtube"))?),
        "related" => Value::Array(idx.related_videos(
            source.unwrap_or("youtube"),
            &crate::sources::youtube_id(a.arg(1, "video id or URL")?),
        )?),
        other => bail!("unknown sources command: {other} (search, list, tags, related)"),
    };
    if a.json() {
        println!("{}", pretty(&out));
        return Ok(());
    }
    let rows = out.as_array().cloned().unwrap_or_default();
    match sub {
        "search" => print_source_hits(&a.words(1, "query")?, source, &rows),
        "list" => print_source_list(&rows),
        "tags" => print_tags(source.unwrap_or("youtube"), &rows),
        _ => print_related(a.arg(1, "video")?, &rows),
    }
    Ok(())
}

fn print_source_hits(query: &str, source: Option<&str>, rows: &[Value]) {
    if rows.is_empty() {
        println!("No results found.");
        return;
    }
    let scope = source.map_or_else(|| "[all sources]".to_string(), |s| format!("[{s}]"));
    println!("\nSearch: '{query}' {scope} ({} results):\n", rows.len());
    for (i, r) in rows.iter().enumerate() {
        let mut chapter = String::new();
        if !s(r, "chapter").is_empty() {
            chapter = format!(" [{}", s(r, "chapter"));
            if !s(r, "start_time").is_empty() {
                chapter += &format!(" @ {}", s(r, "start_time"));
            }
            chapter += "]";
        }
        println!(
            "{}. [{}] {}{chapter}  (score {})",
            i + 1,
            s(r, "source_type"),
            clip(s(r, "title"), 80),
            r["score"]
        );
        for (prefix, key, n) in [
            ("", "url", 500),
            ("Tags: ", "tags", 500),
            ("", "content", 120),
        ] {
            if !s(r, key).is_empty() {
                println!("   {prefix}{}", clip(s(r, key), n));
            }
        }
        println!();
    }
}

fn print_source_list(rows: &[Value]) {
    if rows.is_empty() {
        println!("No sources indexed. Run: index-telegram or index-youtube");
        return;
    }
    println!("\nIndexed sources ({}):\n", rows.len());
    let mut total = 0;
    for r in rows {
        let mut extra = String::new();
        if let Some(v) = r.get("videos") {
            extra = format!("  ({v} videos, {} chunks)", r["video_chunks"]);
        }
        if let Some(m) = r.get("makers") {
            extra += &format!("  ({m} makers)");
        }
        let count = r["count"].as_i64().unwrap_or(0);
        total += count;
        println!(
            "  {:12} {count:4} docs{extra}  {}",
            s(r, "source"),
            s(r, "path")
        );
    }
    println!("\n  Total: {total} documents");
}

fn print_tags(source: &str, rows: &[Value]) {
    if rows.is_empty() {
        println!("No tags found. Re-index videos to generate auto-tags.");
        return;
    }
    println!("\nTopics in [{source}] ({} tags):\n", rows.len());
    for t in rows {
        let conf = t["avg_confidence"]
            .as_f64()
            .map_or_else(String::new, |c| format!("  (avg {:.0}%)", c * 100.0));
        println!("  {:3}  {}{conf}", t["count"], s(t, "name"));
    }
}

fn print_related(video: &str, rows: &[Value]) {
    let id = crate::sources::youtube_id(video);
    if rows.is_empty() {
        println!("No related videos found for {id}");
        return;
    }
    println!("\nRelated videos for {id} ({}):\n", rows.len());
    for r in rows {
        let rel = r["relevance"]
            .as_f64()
            .filter(|x| *x != 0.0)
            .map_or_else(String::new, |x| format!(" relevance: {x:.2}"));
        println!(
            "  [{} shared{rel}] {}",
            r["overlap"],
            clip(s(r, "title"), 70)
        );
        let tags: Vec<&str> = r["shared_tags"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        if !tags.is_empty() {
            println!("    Tags: {}", tags.join(", "));
        }
        if !s(r, "url").is_empty() {
            println!("    {}", s(r, "url"));
        }
        println!();
    }
}

/// The path a subcommand points the portfolio at, for commands in main.rs.
pub fn db_path(a: &Args) -> Option<&Path> {
    a.vals.get("db-path").map(Path::new)
}

#[cfg(test)]
mod parse_tests {
    use super::Args;

    #[test]
    fn after_a_double_dash_everything_is_the_query() {
        let raw: Vec<String> = ["-n", "3", "--", "-agent", "--memory"]
            .map(String::from)
            .to_vec();
        let a = Args::parse(&raw).unwrap();
        assert_eq!(a.pos, ["-agent", "--memory"]);
        assert_eq!(a.val("limit"), Some("3"));
    }
}
