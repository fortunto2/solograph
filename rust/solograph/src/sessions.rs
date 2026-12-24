//! Search over Claude Code transcripts, including the ones the disk has deleted.
//! Port of session_search.py: same store, same reader, same coverage report.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use anyhow::Result;
use memchr::memmem;
use serde_json::{Map, Value, json};

use crate::fts::{Doc, FtsStore, SyncReport};
use crate::paths::{env_path, home};

/// '-Users-john-projects-MyApp-ios' → 'MyApp/ios'; no 'projects' → last segment.
pub fn derive_project_name(dir_name: &str) -> String {
    let parts: Vec<&str> = dir_name.trim_start_matches('-').split('-').collect();
    match parts.iter().position(|p| *p == "projects") {
        Some(i) if i + 1 < parts.len() => parts[i + 1..].join("/"),
        Some(_) => "projects".into(),
        None => parts
            .last()
            .map_or_else(|| dir_name.to_string(), |s| s.to_string()),
    }
}

/// What a slash command was called with: "/solo:research therapist marketplace".
/// Claude Code writes it as tags, and every user text starting with '<' used to
/// be dropped with them (review, 28 Oct 2026).
fn slash_command(text: &str) -> Option<String> {
    // Only what opens with the tags: a pasted transcript holds them too.
    if !text.trim_start().starts_with("<command-") {
        return None;
    }
    let tag = |t: &str| -> Option<&str> {
        let open = format!("<{t}>");
        let start = text.find(&open)? + open.len();
        let end = text[start..].find(&format!("</{t}>"))? + start;
        Some(text[start..end].trim())
    };
    let name = tag("command-name")?;
    let args = tag("command-args").unwrap_or("");
    Some(format!("{name} {args}").trim().to_string())
}

/// Blocks Claude Code writes into a user turn. Every text starting with '<' used to
/// be dropped for their sake, a prompt after a paste or an HTML tag with them
/// (review, 24 Dec 2026).
const SYSTEM_TAGS: [&str; 12] = [
    "task-notification",
    "system-reminder",
    "local-command-caveat",
    "local-command-stdout",
    "local-command-stderr",
    "bash-input",
    "bash-stdout",
    "bash-stderr",
    "command-message",
    "ide_opened_file",
    "ide_selection",
    "artifact-content-authored-by-others",
];
static PASTE_TAG: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
    regex::Regex::new(r"</?pasted_content\b[^>]*>").expect("static regex")
});

/// A text block without the system blocks it opens with and without the tags around
/// a paste, whose text stays. A system block that never closes is all system.
fn own_text(text: &str) -> std::borrow::Cow<'_, str> {
    let mut rest = text;
    while let Some(open) = rest.trim_start().strip_prefix('<') {
        let Some(tag) = SYSTEM_TAGS.iter().find(|t| {
            open.strip_prefix(**t)
                .is_some_and(|r| r.starts_with(['>', ' ', '\n']))
        }) else {
            break;
        };
        let close = format!("</{tag}>");
        let Some(at) = open.find(&close) else {
            return "".into();
        };
        rest = open[at + close.len()..].trim_start();
    }
    PASTE_TAG.replace_all(rest, "")
}

/// Whether a user text block is what the person typed: a prompt (with or without
/// "[Image #N]") or a slash command, not text Claude Code adds in tags
/// (`<task-notification>`, `<local-command-stdout>`) or writes itself
/// ("[Request interrupted by user]"). Skill bodies and image notes are `isMeta`
/// lines, judged before the text.
pub fn typed(text: &str) -> bool {
    slash_command(text).is_some()
        || !(own_text(text).trim().is_empty() || text.starts_with("[Request interrupted"))
}

/// A path as one shell word.
fn shell_quote(p: &str) -> String {
    if p.chars()
        .all(|c| c.is_ascii_alphanumeric() || "/._-~".contains(c))
    {
        p.to_string()
    } else {
        format!("'{}'", p.replace('\'', "'\\''"))
    }
}

pub fn claude_dir() -> PathBuf {
    env_path("CLAUDE_SESSIONS_DIR").unwrap_or_else(|| home().join(".claude"))
}

pub fn default_db_path() -> PathBuf {
    env_path("CODEGRAPH_SESSIONS_DB")
        .unwrap_or_else(|| home().join(".solo").join("sessions"))
        .join("search.db")
}

/// Batch runs (`claude -p` from /tmp, an agent's scratchpad), not conversations.
const BATCH_DIRS: [&str; 3] = ["-private-tmp", "-tmp-", "-private-var-folders"];

/// (session_id, path) for conversation transcripts; None if the directory cannot be read.
pub fn transcript_files(projects_dir: &Path) -> Option<Vec<(String, PathBuf)>> {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(projects_dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    dirs.sort();
    let mut by_id: HashMap<String, PathBuf> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    for dir in dirs {
        let name = dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if !dir.is_dir() || BATCH_DIRS.iter().any(|b| name.starts_with(b)) || name == "-tmp" {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
        paths.sort();
        for p in paths {
            if p.extension().is_some_and(|x| x == "jsonl") && p.is_file() {
                let id = p
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned();
                if by_id.insert(id.clone(), p).is_none() {
                    order.push(id);
                }
            }
        }
    }
    Some(
        order
            .into_iter()
            .map(|id| {
                let p = by_id.remove(&id).unwrap_or_default();
                (id, p)
            })
            .collect(),
    )
}

// Byte markers checked before parsing: tool results are most of a transcript's
// bytes and none of its text, so they are never parsed.
const USER: &[u8] = br#""type":"user""#;
const ASSISTANT: &[u8] = br#""type":"assistant""#;
const TITLE: &[u8] = br#""type":"ai-title""#;
const META: &[u8] = br#""isMeta":true"#;
const TOOL_RESULT: &[u8] = br#""toolUseResult""#;
/// The one tool result that is the person's words: the answers of a question dialog.
const ANSWERS: &[u8] = br#""answers":{"#;
const TEXT_BLOCK: &[u8] = br#""type":"text""#;
const FILE_TOOLS: [&str; 2] = ["Edit", "Write"];
const FILE_TOOL_MARKERS: [&[u8]; 2] = [br#""name":"Edit""#, br#""name":"Write""#];

fn has(hay: &[u8], needle: &[u8]) -> bool {
    memmem::find(hay, needle).is_some()
}

fn worth_parsing(line: &[u8]) -> bool {
    if has(line, USER) {
        !has(line, META) && (!has(line, TOOL_RESULT) || has(line, ANSWERS))
    } else if has(line, ASSISTANT) {
        has(line, TEXT_BLOCK) || FILE_TOOL_MARKERS.iter().any(|m| has(line, m))
    } else {
        has(line, TITLE)
    }
}

/// What was asked and answered in a question dialog: "question\nanswer", with the
/// note the person added, one per question.
fn dialog_answers(result: &Value) -> Vec<String> {
    let (Some(answers), Some(_)) = (
        result.get("answers").and_then(Value::as_object),
        result.get("questions").and_then(Value::as_array),
    ) else {
        return Vec::new();
    };
    answers
        .iter()
        .filter_map(|(q, a)| {
            let a = a.as_str().map_or_else(|| a.to_string(), str::to_string);
            let note = result["annotations"][q]["notes"].as_str().unwrap_or("");
            Some(format!("{q}\n{a} {note}").trim_end().to_string()).filter(|t| !t.is_empty())
        })
        .collect()
}

const CWD_KEY: &[u8] = br#""cwd":""#;

/// Add the working directories a raw line names to `seen`. Found in the bytes: most
/// lines are tool results that are never parsed, and `cd` moves the session on them.
fn note_cwds(line: &[u8], seen: &mut Vec<String>) {
    for at in memmem::find_iter(line, CWD_KEY) {
        let from = at + CWD_KEY.len() - 1;
        let mut end = from + 1;
        while end < line.len() && line[end] != b'"' {
            end += if line[end] == b'\\' { 2 } else { 1 };
        }
        if let Some(raw) = line.get(from..=end)
            && let Ok(cwd) = serde_json::from_slice::<String>(raw)
            && !cwd.is_empty()
            && !seen.contains(&cwd)
        {
            seen.push(cwd);
        }
    }
}

static IMAGE_MARK: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
    regex::Regex::new(r"^\s*(\[Image #\d+\]\s*)+").expect("static regex")
});

/// A prompt as a title: "[Image #3]" markers dropped, and None for lines Claude
/// Code writes itself ("[Request interrupted by user for tool use]" was the title
/// of 82 archived sessions).
pub fn clean_title(text: &str) -> Option<String> {
    let t = IMAGE_MARK.replace(text, "");
    let t = t.trim();
    if t.is_empty() || t.starts_with("[Request interrupted") {
        return None;
    }
    Some(t.to_string())
}

/// Titles stored before clean_title existed, fixed in place: a system line or an
/// "[Image #N]" prefix becomes the first real prompt. Archived summaries list
/// their prompts as "1. …"; live documents start with theirs.
/// `PRAGMA user_version` of a session index whose titles have been through retitle().
const TITLES_CLEANED: i64 = 1;
/// The same, once the transcripts still on disk are due to be read again in full by
/// a reader that keeps more of them. Bump it when read_transcript does.
const REREAD: i64 = 2;

fn retitle(store: &FtsStore) -> Result<usize> {
    let rows: Vec<(i64, String, String)> = store
        .db
        .prepare("SELECT rowid, title, body FROM fts WHERE title LIKE '[%'")?
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
        .collect::<rusqlite::Result<_>>()?;
    static NUMBERED: std::sync::LazyLock<regex::Regex> =
        std::sync::LazyLock::new(|| regex::Regex::new(r"(?m)^\d+\. (.+)$").expect("static regex"));
    let mut fixed = 0;
    for (rowid, title, body) in rows {
        let numbered: Vec<&str> = NUMBERED
            .captures_iter(&body)
            .filter_map(|c| c.get(1))
            .map(|m| m.as_str())
            .collect();
        let candidates: Vec<&str> = if body.contains("\nPrompts:\n") && !numbered.is_empty() {
            numbered
        } else {
            std::iter::once(title.as_str())
                .chain(body.split("\n\n"))
                .collect()
        };
        let Some(new) = candidates.into_iter().find_map(clean_title) else {
            continue;
        };
        let new: String = new.replace('\n', " ").chars().take(200).collect();
        if new != title {
            store.db.execute(
                "UPDATE fts SET title = ? WHERE rowid = ?",
                rusqlite::params![new, rowid],
            )?;
            fixed += 1;
        }
    }
    Ok(fixed)
}

/// The searchable text of a transcript from `offset` on, and where reading stopped.
///
/// Prompts, answers and edited files, in order. Skill expansions (isMeta) are
/// skipped. A last line without its newline is still being written: reading
/// stops before it, and `end` says where to resume.
pub fn read_transcript(path: &Path, offset: i64) -> Result<Doc> {
    let mut file = BufReader::with_capacity(1 << 20, File::open(path)?);
    file.seek(SeekFrom::Start(offset as u64))?;
    let (mut parts, mut title, mut first_prompt) =
        (Vec::<String>::new(), String::new(), String::new());
    let mut meta: Map<String, Value> = Map::new();
    let mut cwds: Vec<String> = Vec::new();
    let mut end = offset;
    let mut raw = Vec::new();
    loop {
        raw.clear();
        if file.read_until(b'\n', &mut raw)? == 0 || raw.last() != Some(&b'\n') {
            break;
        }
        end += raw.len() as i64;
        note_cwds(&raw, &mut cwds);
        if !worth_parsing(&raw) {
            continue;
        }
        let Ok(Value::Object(obj)) = serde_json::from_slice::<Value>(&raw) else {
            continue;
        };
        let typ = obj.get("type").and_then(Value::as_str).unwrap_or("");
        if typ == "ai-title" {
            if let Some(t) = obj
                .get("aiTitle")
                .and_then(Value::as_str)
                .filter(|t| !t.is_empty())
            {
                title = t.to_string();
            }
            continue;
        }
        if obj.get("cwd").is_some_and(crate::fts::truthy) && !meta.contains_key("project_path") {
            meta.insert("project_path".into(), obj["cwd"].clone());
            meta.insert(
                "branch".into(),
                obj.get("gitBranch").cloned().unwrap_or_else(|| json!("")),
            );
        }
        if let Some(ts) = obj.get("timestamp").filter(|v| crate::fts::truthy(v)) {
            meta.entry("started_at").or_insert_with(|| ts.clone());
            meta.insert("ended_at".into(), ts.clone());
        }
        if let Some(result) = obj.get("toolUseResult") {
            parts.extend(dialog_answers(result));
            continue;
        }
        let content = obj.get("message").and_then(|m| m.get("content"));
        let blocks: Vec<Value> = match content {
            Some(Value::String(s)) => vec![json!({"type": "text", "text": s})],
            Some(Value::Array(a)) => a.clone(),
            _ => Vec::new(),
        };
        for block in blocks.iter().filter_map(Value::as_object) {
            match block.get("type").and_then(Value::as_str) {
                Some("text") => {
                    let text = block.get("text").and_then(Value::as_str).unwrap_or("");
                    if typ == "user"
                        && let Some(cmd) = slash_command(text)
                    {
                        if first_prompt.is_empty() {
                            first_prompt = cmd.clone();
                        }
                        parts.push(cmd);
                        continue;
                    }
                    let text = own_text(text);
                    if text.trim().chars().count() > 5 {
                        if typ == "user" && first_prompt.is_empty() {
                            first_prompt = clean_title(&text).unwrap_or_default();
                        }
                        parts.push(text.into_owned());
                    }
                }
                Some("tool_use")
                    if block
                        .get("name")
                        .and_then(Value::as_str)
                        .is_some_and(|n| FILE_TOOLS.contains(&n)) =>
                {
                    let fp = block
                        .get("input")
                        .and_then(|i| i.get("file_path"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    if !fp.is_empty() {
                        parts.push(format!("Edited: {fp}"));
                    }
                }
                _ => {}
            }
        }
    }
    if offset == 0 && title.is_empty() {
        title = first_prompt
            .replace('\n', " ")
            .trim()
            .chars()
            .take(200)
            .collect();
    }
    // Only a session that moved carries the list: privacy is judged on all of it.
    if cwds
        .iter()
        .any(|c| meta.get("project_path").and_then(Value::as_str) != Some(c))
    {
        meta.insert("cwds".into(), json!(cwds));
    }
    let label = derive_project_name(
        &path
            .parent()
            .and_then(Path::file_name)
            .unwrap_or_default()
            .to_string_lossy(),
    );
    // The working directory names the project; the Claude dir name split on '-'
    // turned "video-analyzer" into "analyzer" (review, 28 Oct 2026). `kind` holds
    // the full path, so a project filter (substring) matches its real name.
    let cwd = meta
        .get("project_path")
        .and_then(Value::as_str)
        .unwrap_or("");
    let project = Path::new(cwd)
        .file_name()
        .map_or_else(|| label.clone(), |n| n.to_string_lossy().into_owned());
    let kind = if cwd.is_empty() {
        label
    } else {
        cwd.to_string()
    };
    let mut full = Map::new();
    full.insert(
        "session_id".into(),
        json!(path.file_stem().unwrap_or_default().to_string_lossy()),
    );
    full.insert("project".into(), json!(project));
    full.extend(meta);
    Ok(Doc {
        title,
        keys: String::new(),
        body: parts.join("\n\n"),
        kind,
        meta: full,
        end: Some(end),
    })
}

/// Rows written before a session's project was its working directory: `kind`
/// becomes the path and `project` its last part. The same repairs a project name
/// that the tail of a grown session overwrote ("analyzer" for "video-analyzer",
/// before 24 Dec 2026). Writes only when a row needs it, so an index already
/// relabelled costs one read.
fn relabel(store: &FtsStore) -> Result<()> {
    let name = |pp: &str| {
        Path::new(pp)
            .file_name()
            .map_or_else(|| pp.to_string(), |n| n.to_string_lossy().into_owned())
    };
    let rows: Vec<(String, String, Option<String>, Option<String>)> = store
        .db
        .prepare(
            "SELECT doc_id, json_extract(meta, '$.project_path') AS pp, kind, \
             json_extract(meta, '$.project') FROM docs WHERE coalesce(pp, '') != ''",
        )?
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?
        .collect::<rusqlite::Result<_>>()?;
    let wrong: Vec<(String, String, String)> = rows
        .into_iter()
        .map(|(id, pp, kind, project)| (name(&pp), id, pp, kind, project))
        .filter(|(n, _, pp, kind, project)| {
            kind.as_ref() != Some(pp) || project.as_ref() != Some(n)
        })
        .map(|(n, id, pp, ..)| (id, pp, n))
        .collect();
    if wrong.is_empty() {
        return Ok(());
    }
    let tx = store.db.unchecked_transaction()?;
    for (doc_id, pp, name) in wrong {
        tx.execute(
            "UPDATE docs SET kind = ?2, meta = json_set(meta, '$.project', ?3) WHERE doc_id = ?1",
            rusqlite::params![doc_id, pp, name],
        )?;
    }
    tx.commit()?;
    Ok(())
}

/// A session under a folder holding one of these is never indexed.
pub const PRIVATE_MARKERS: [&str; 2] = [".solograph-private", ".metadata_never_index"];

/// Sessions once judged private, and the marked folder that made them so. The
/// verdict outlives the marker: a folder moved, deleted or on an unmounted disk has
/// none, and its sessions used to become searchable (review, 24 Dec 2026). Only
/// `release` takes it back.
const PRIVATE_TABLE: &str = "CREATE TABLE IF NOT EXISTS solograph_private(
    doc_id TEXT PRIMARY KEY, root TEXT NOT NULL)";

/// The first working directory a transcript names, empty when it names none. An
/// error is not "none": a file that would not open once had its text, the only
/// copy, deleted as private.
fn session_cwd(path: &Path) -> std::io::Result<String> {
    let f = File::open(path)?;
    for (i, line) in BufReader::new(f).split(b'\n').enumerate() {
        let line = line?;
        if has(&line, br#""cwd""#)
            && let Ok(Value::Object(o)) = serde_json::from_slice::<Value>(&line)
        {
            return Ok(o
                .get("cwd")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string());
        }
        if i > 200 {
            break;
        }
    }
    Ok(String::new())
}

/// The marked folder `cwd` is in, itself included.
pub(crate) fn private_root(cwd: &str) -> Option<PathBuf> {
    if cwd.is_empty() {
        return None;
    }
    Path::new(cwd)
        .ancestors()
        .find(|p| PRIVATE_MARKERS.iter().any(|m| p.join(m).exists()))
        .map(Path::to_path_buf)
}

pub(crate) fn is_private(cwd: &str) -> bool {
    private_root(cwd).is_some()
}

/// Which folders are private, for one sync: marked now, or remembered as marked.
/// Each folder is looked at once.
struct Privacy {
    known: HashSet<String>,
    roots: Vec<PathBuf>,
    judged: HashMap<String, Option<PathBuf>>,
}

impl Privacy {
    fn load(db: &rusqlite::Connection) -> Result<Self> {
        let rows: Vec<(String, String)> = db
            .prepare("SELECT doc_id, root FROM solograph_private")?
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?;
        let roots: HashSet<PathBuf> = rows.iter().map(|(_, r)| PathBuf::from(r)).collect();
        Ok(Self {
            known: rows.into_iter().map(|(id, _)| id).collect(),
            roots: roots.into_iter().collect(),
            judged: HashMap::new(),
        })
    }

    fn root(&mut self, cwd: &str) -> Option<PathBuf> {
        if let Some(r) = self.judged.get(cwd) {
            return r.clone();
        }
        let r = private_root(cwd).or_else(|| {
            self.roots
                .iter()
                .find(|r| Path::new(cwd).starts_with(r))
                .cloned()
        });
        self.judged.insert(cwd.to_string(), r.clone());
        r
    }
}

const GONE: &str = "deleted from disk; this text is the only copy";

pub struct SessionSearch {
    pub store: FtsStore,
    projects_dir: PathBuf,
    /// Each transcript's first working directory, which never changes once
    /// written. The privacy verdict is not cached: a marker can appear any time.
    cwds: HashMap<PathBuf, String>,
}

/// The Claude Code session asking. Claude Code passes its id to MCP servers and
/// to the shell, but an MCP server outlives `/clear`, which starts a new session
/// with the old id still in the server's environment. So the id is checked
/// against the transcripts of the project directory: the asking session's was
/// written in the last minutes. The environment's id when it is one of those (or
/// when nothing can be checked), else the only live one, else none.
///
/// `claude`: the call comes from Claude Code. From another client or a terminal the
/// live transcript is somebody else's, often the newest answer there is, and only an
/// id given in the environment counts.
pub fn calling_session(claude: bool) -> Option<String> {
    let env = std::env::var("CLAUDE_CODE_SESSION_ID")
        .ok()
        .filter(|s| !s.is_empty());
    if !claude {
        return env;
    }
    let project = env_path("CLAUDE_PROJECT_DIR").or_else(|| std::env::current_dir().ok())?;
    let live = live_sessions(&claude_dir(), &project, std::time::SystemTime::now());
    pick_session(env, &live)
}

fn pick_session(env: Option<String>, live: &[String]) -> Option<String> {
    match (env, live) {
        (Some(e), _) if live.is_empty() || live.contains(&e) => Some(e),
        (_, [one]) => Some(one.clone()),
        _ => None,
    }
}

/// Sessions of `project` whose transcript changed in the last two minutes, or one
/// of their subagents' (`<id>/subagents/*.jsonl`): a session waiting on a subagent
/// writes nothing itself, and the subagent's calls are its calls. Claude Code keeps
/// them in `projects/<the path with every other character as ->`.
fn live_sessions(claude: &Path, project: &Path, now: std::time::SystemTime) -> Vec<String> {
    let name: String = project
        .to_string_lossy()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    let recent = |p: &Path| {
        std::fs::metadata(p)
            .and_then(|m| m.modified())
            .is_ok_and(|m| now.duration_since(m).is_ok_and(|d| d.as_secs() <= 120))
    };
    let files = |dir: PathBuf| {
        std::fs::read_dir(dir)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
    };
    files(claude.join("projects").join(name))
        .filter(|p| p.extension().is_some_and(|x| x == "jsonl"))
        .filter(|p| recent(p) || files(p.with_extension("").join("subagents")).any(|s| recent(&s)))
        .filter_map(|p| Some(p.file_stem()?.to_string_lossy().into_owned()))
        .collect()
}

impl SessionSearch {
    pub fn open(db_path: Option<&Path>, sessions_root: Option<&Path>) -> Result<Self> {
        let db = db_path.map_or_else(default_db_path, Path::to_path_buf);
        let root = sessions_root.map_or_else(claude_dir, Path::to_path_buf);
        let mut store = FtsStore::open(&db)?;
        store.db.execute_batch(PRIVATE_TABLE)?;
        store.redact_existing()?;
        // Once per index, not per open: the scan reads every row of the FTS table,
        // bodies included (tens of MB), which made each CLI call ~2 s. New documents
        // get a clean title when they are written.
        let version: i64 = store
            .db
            .query_row("PRAGMA user_version", [], |r| r.get(0))?;
        if version < TITLES_CLEANED {
            retitle(&store)?;
        }
        if version < REREAD {
            // Archived rows are left: their transcripts are gone.
            store.db.execute_batch(&format!(
                "BEGIN IMMEDIATE; \
                 UPDATE docs SET mtime = NULL, offset = NULL WHERE gone = 0; \
                 PRAGMA user_version = {REREAD}; COMMIT;"
            ))?;
        }
        relabel(&store)?;
        Ok(Self {
            store,
            projects_dir: root.join("projects"),
            cwds: HashMap::new(),
        })
    }

    /// Judged per transcript, every sync. It used to be cached per Claude project
    /// dir from that dir's first transcript, for the server's lifetime (review,
    /// 28 Oct 2026): a cwd-less first file made a private session searchable, and
    /// a marker added while the server ran was ignored.
    fn cwd_of(&mut self, path: &Path) -> std::io::Result<String> {
        if let Some(c) = self.cwds.get(path) {
            return Ok(c.clone());
        }
        let c = session_cwd(path)?;
        // Not cached while empty: the first lines of a new transcript carry none.
        if !c.is_empty() {
            self.cwds.insert(path.to_path_buf(), c.clone());
        }
        Ok(c)
    }

    /// Drop every stored session, archived ones too, that ran in a private folder at
    /// any point, and remember it. Returns how many went.
    fn purge_private(&mut self, privacy: &mut Privacy) -> Result<usize> {
        let rows: Vec<(String, Option<String>, Option<String>)> = self
            .store
            .db
            .prepare(
                "SELECT doc_id, json_extract(meta, '$.project_path'), \
                 json_extract(meta, '$.cwds') FROM docs",
            )?
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
            .collect::<rusqlite::Result<_>>()?;
        // An archived row with no recorded folder was imported from the old vector
        // store; there is nothing to check it against, and it is the only copy.
        let mut found: Vec<(String, PathBuf)> = Vec::new();
        for (id, pp, cwds) in rows {
            let cwds: Vec<String> = cwds
                .and_then(|c| serde_json::from_str(&c).ok())
                .unwrap_or_default();
            if let Some(root) = pp.iter().chain(&cwds).find_map(|c| privacy.root(c)) {
                found.push((id, root));
            }
        }
        self.remember_private(privacy, &found)?;
        self.store
            .forget(&found.iter().map(|(id, _)| id.clone()).collect())?;
        Ok(found.len())
    }

    /// Record verdicts, before the text goes: an interrupted run leaves a session
    /// marked and stored, which the next sync clears, never the reverse.
    fn remember_private(&self, privacy: &mut Privacy, found: &[(String, PathBuf)]) -> Result<()> {
        for (id, root) in found {
            if privacy.known.insert(id.clone()) {
                self.store.db.execute(
                    "INSERT OR IGNORE INTO solograph_private(doc_id, root) VALUES (?, ?)",
                    [id.as_str(), &*root.to_string_lossy()],
                )?;
            }
        }
        Ok(())
    }

    /// Take back the private verdict of `folder`, which no longer has a marker: its
    /// sessions still on disk are indexed on the next sync. Returns how many.
    pub fn release(&mut self, folder: &Path) -> Result<usize> {
        if let Some(root) = private_root(&folder.to_string_lossy()) {
            anyhow::bail!("{} still holds a private marker", root.display());
        }
        Ok(self.store.db.execute(
            "DELETE FROM solograph_private WHERE root = ?",
            [folder.to_string_lossy()],
        )?)
    }

    /// Sync the index with the transcripts on disk. None = directory unreadable.
    pub fn sync(&mut self) -> Result<Option<(SyncReport, usize, usize)>> {
        let Some(files) = transcript_files(&self.projects_dir) else {
            return Ok(None);
        };
        let mut privacy = Privacy::load(&self.store.db)?;
        let mut private: HashSet<String> = HashSet::new();
        let mut found: Vec<(String, PathBuf)> = Vec::new();
        let mut unread: Vec<String> = Vec::new();
        let mut readable: Vec<(String, PathBuf)> = Vec::new();
        for (id, p) in files {
            if privacy.known.contains(&id) {
                private.insert(id);
                continue;
            }
            match self.cwd_of(&p) {
                // No cwd at all is kept out too: with nothing to check, the safe
                // answer is no. It is not remembered: the first lines may lack one.
                Ok(cwd) if cwd.is_empty() => {
                    private.insert(id);
                }
                Ok(cwd) => match privacy.root(&cwd) {
                    Some(root) => {
                        private.insert(id.clone());
                        found.push((id, root));
                    }
                    None => readable.push((id, p)),
                },
                // Claude Code deleted it since the listing: archived, like any other.
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(_) => unread.push(id),
            }
        }
        self.remember_private(&mut privacy, &found)?;
        self.store.forget(&private)?;
        self.purge_private(&mut privacy)?;
        let files = readable;
        let parse = |p: &Path| read_transcript(p, 0).map(Some);
        let append = |p: &Path, off: i64| read_transcript(p, off);
        let mut report = self.store.sync(&files, &parse, true, Some(&append))?;
        let on_disk = files.len() + unread.len();
        report.failed.extend(unread);
        let mut skipped = private.len();
        // What was just read may have moved into a private folder half-way.
        if report.read > 0 {
            let moved = self.purge_private(&mut privacy)?;
            report.indexed -= moved as i64;
            skipped += moved;
        }
        Ok(Some((report, on_disk, skipped)))
    }

    /// Sessions for `query`, without `skip`: the session asking, whose prompt holds
    /// the very words searched for, so it came first in 7 of 18 agent searches
    /// (Oct 2026).
    pub fn search(
        &mut self,
        query: &str,
        n_results: usize,
        project: Option<&str>,
        skip: Option<&str>,
    ) -> Result<Value> {
        let synced = self.sync()?;
        let mut results = Vec::new();
        let extra = usize::from(skip.is_some());
        let hits = self.ranked(query, n_results.saturating_add(extra), project)?;
        let skipped = hits.iter().any(|h| h["doc_id"].as_str() == skip);
        for hit in hits
            .into_iter()
            .filter(|h| h["doc_id"].as_str() != skip)
            .take(n_results)
        {
            let doc_id = hit["doc_id"].as_str().unwrap_or("").to_string();
            let mut r = Map::new();
            r.insert("session_id".into(), json!(doc_id));
            r.insert(
                "project".into(),
                hit.get("project")
                    .cloned()
                    .unwrap_or_else(|| hit["kind"].clone()),
            );
            r.insert(
                "started_at".into(),
                hit.get("started_at").cloned().unwrap_or_else(|| json!("")),
            );
            r.insert("title".into(), hit["title"].clone());
            r.insert("snippet".into(), hit["snippet"].clone());
            r.insert("score".into(), hit["score"].clone());
            if hit["gone"] == true {
                r.insert("transcript".into(), json!(GONE));
            } else if let Some(pp) = hit.get("project_path").filter(|v| crate::fts::truthy(v)) {
                let pp = pp.as_str().map_or_else(|| pp.to_string(), str::to_string);
                r.insert(
                    "resume".into(),
                    json!(format!(
                        "cd {} && claude --resume {doc_id}",
                        shell_quote(&pp)
                    )),
                );
            }
            results.push(Value::Object(r));
        }
        let mut cov = coverage(synced.as_ref(), self.store.count()?);
        if skipped {
            cov["skipped_session"] = json!(skip);
        }
        Ok(json!({"results": results, "coverage": cov}))
    }
}

impl SessionSearch {
    /// One session read for `query`: the `n` passages that hold most of its words.
    /// `session` is a session_id from a search, or its first characters.
    pub fn read(&mut self, session: &str, query: &str, n: usize) -> Result<Value> {
        self.sync()?;
        let rows: Vec<(String, Option<String>, i64, String, String)> = self
            .store
            .db
            .prepare(
                "SELECT d.doc_id, d.meta, d.gone, f.title, f.body FROM docs d \
                 JOIN fts f ON f.rowid = d.id WHERE substr(d.doc_id, 1, length(?1)) = ?1 LIMIT 2",
            )?
            .query_map([session.trim()], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
            })?
            .collect::<rusqlite::Result<_>>()?;
        let (doc_id, meta, gone, title, body) = match rows.as_slice() {
            [one] => one,
            [] => return Ok(json!({"error": format!("No session {session} in the index")})),
            _ => return Ok(json!({"error": format!("{session} starts more than one session id")})),
        };
        let meta: Value = meta
            .as_deref()
            .and_then(|m| serde_json::from_str(m).ok())
            .unwrap_or(Value::Null);
        let expr = any_word(query, self.respelt(query).as_deref());
        let passages: Vec<Value> = crate::text::passages(body, &expr, n, 700)
            .into_iter()
            .map(|(part, text)| json!({"part": part, "text": text}))
            .collect();
        Ok(json!({
            "session_id": doc_id,
            "project": meta.get("project").cloned().unwrap_or(Value::Null),
            "started_at": meta.get("started_at").cloned().unwrap_or(Value::Null),
            "title": title,
            "parts": body.split("\n\n").count(),
            "passages": passages,
            "transcript": if *gone == 1 { GONE } else { "on disk" },
        }))
    }
}

/// Any word of `query` in either spelling: the widest search pass, and what a read
/// looks for. `fixed` is the query respelt, when it had a typo.
fn any_word(query: &str, fixed: Option<&str>) -> String {
    crate::text::union(
        &crate::text::match_expression(query),
        &crate::text::match_expression(fixed.unwrap_or(query)),
    )
}

impl SessionSearch {
    /// The query with its typos fixed (fts/spell.rs), when it had any. A failed
    /// lookup is no fix: the query as written still searches.
    fn respelt(&self, query: &str) -> Option<String> {
        self.store.respell(query, &[]).ok().flatten()
    }

    /// All the query's words before some of them. Measured on 37 known-answer
    /// sessions (27 Oct 2026): recall@1 26 → 29, recall@5 30 → 32. Title weight
    /// 1 or 10 instead of 3 and a recency boost did not help, and were left out.
    /// A query whose words never meet in one session falls back to OR, as before.
    fn ranked(
        &self,
        query: &str,
        n: usize,
        project: Option<&str>,
    ) -> Result<Vec<Map<String, Value>>> {
        // Passes in turn, each filling what the one before left: every word as
        // written, every word in either spelling, any word in either. A typo drops
        // its word from the first (fts/spell.rs); a session that holds the words as
        // written, typos and all ("придуматьк"), stays first.
        let fixed = self.respelt(query);
        let mut passes = vec![crate::text::all_terms(query)];
        if let Some(q) = &fixed {
            passes.push(crate::text::all_terms_either(query, q));
        }
        passes.push(any_word(query, fixed.as_deref()));
        passes.dedup();
        let mut hits: Vec<Map<String, Value>> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        for expr in &passes {
            if hits.len() >= n {
                break;
            }
            for h in self.store.search_expr(expr, n, project)? {
                if hits.len() < n && seen.insert(h["doc_id"].to_string()) {
                    hits.push(h);
                }
            }
        }
        Ok(hits)
    }
}

/// What this answer could see. Never "complete" when we could not look.
pub fn coverage(synced: Option<&(SyncReport, usize, usize)>, indexed: i64) -> Value {
    let Some((r, on_disk, private)) = synced else {
        return json!({
            "status": "unknown",
            "indexed": indexed,
            "why": "the transcript directory is missing or unreadable; only the archive was searched",
        });
    };
    let mut cov = Map::new();
    cov.insert("on_disk".into(), json!(on_disk));
    cov.insert("indexed".into(), json!(r.indexed));
    cov.insert("archived".into(), json!(r.gone));
    cov.insert("read_now".into(), json!(r.read));
    cov.insert("private_skipped".into(), json!(private));
    cov.insert(
        "leaves_out".into(),
        json!("subagents' own transcripts and tool output"),
    );
    if r.failed.is_empty() {
        cov.insert("status".into(), json!("complete"));
    } else {
        cov.insert("status".into(), json!("partial"));
        cov.insert(
            "failed".into(),
            json!(r.failed.iter().take(10).collect::<Vec<_>>()),
        );
        cov.insert(
            "why".into(),
            json!(format!(
                "{} transcript(s) could not be read, so this answer is not about them",
                r.failed.len()
            )),
        );
    }
    Value::Object(cov)
}

#[cfg(test)]
mod tests;
