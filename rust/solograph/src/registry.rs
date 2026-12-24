//! The project registry (registry.yaml): load, merge with the disk, save.
//! Port of registry.py's refresh_registry and detect_stacks.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use anyhow::Result;
use serde::Deserialize;

use crate::paths::{env_path, expand, home};

#[derive(Debug, Clone, Deserialize, Default)]
pub struct Project {
    pub name: String,
    pub path: String,
    #[serde(default = "active")]
    pub status: String,
    pub missing_since: Option<String>,
    #[serde(default)]
    pub stacks: Vec<String>,
    #[serde(default)]
    pub has_git: bool,
    #[serde(default)]
    pub has_claude_md: bool,
    #[serde(default)]
    pub last_commit: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub prd_path: Option<String>,
}

pub const EXCLUDED: &str = "excluded";
impl Project {
    pub fn available(&self) -> bool {
        self.status != EXCLUDED && self.missing_since.is_none()
    }
}

fn active() -> String {
    "active".into()
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct Registry {
    #[serde(default)]
    pub projects: Vec<Project>,
    #[serde(default)]
    pub scan_path: Option<String>,
    #[serde(default)]
    pub last_scan: Option<String>,
}

pub fn default_path() -> PathBuf {
    env_path("CODEGRAPH_REGISTRY").unwrap_or_else(|| home().join(".solo").join("registry.yaml"))
}

pub fn load(path: &Path) -> Result<Option<Registry>> {
    if !path.exists() {
        return Ok(None);
    }
    Ok(Some(serde_yaml::from_str(&std::fs::read_to_string(path)?)?))
}

#[derive(Deserialize, Default)]
struct ScopeFile {
    #[serde(default)]
    scope: Vec<String>,
}

/// The `scope:` names of a `.solograph.yaml`: which repositories are one product.
pub fn load_scope(path: &Path) -> Result<Vec<String>> {
    let f: Option<ScopeFile> = serde_yaml::from_str(&std::fs::read_to_string(path)?)?;
    Ok(f.unwrap_or_default().scope)
}

/// `name|path` per project, in registry order, for the nightly script. With a
/// scope, only those names, and a name the registry lacks is an error: it used
/// to be skipped in silence. Without one, `foreign` projects (someone else's
/// clones) are left out; a scope that names one still gets it.
pub fn listing(reg: &Registry, scope: Option<&[String]>) -> Result<Vec<String>> {
    if let Some(names) = scope {
        let missing: Vec<&str> = names
            .iter()
            .filter(|n| !reg.projects.iter().any(|p| &p.name == *n))
            .map(String::as_str)
            .collect();
        if !missing.is_empty() {
            anyhow::bail!("not in the registry: {}", missing.join(", "));
        }
    }
    Ok(reg
        .projects
        .iter()
        .filter(|p| p.available())
        .filter(|p| match scope {
            Some(names) => names.contains(&p.name),
            None => p.status != FOREIGN,
        })
        .map(|p| format!("{}|{}", p.name, p.path))
        .collect())
}

/// A YAML double-quoted string. JSON escaping covers the C0 controls but leaves
/// DEL, the C1 range and U+FFFE/U+FFFF raw, which YAML refuses: one such byte in
/// one README made every registry read fail (review, 28 Oct 2026).
fn q(s: &str) -> String {
    let json = serde_json::to_string(s).unwrap_or_else(|_| "\"\"".into());
    json.chars()
        .map(|c| match c {
            '\u{7f}'..='\u{9f}' | '\u{fffe}' | '\u{ffff}' => format!("\\u{:04x}", c as u32),
            c => c.to_string(),
        })
        .collect()
}

fn q_opt(s: &Option<String>) -> String {
    s.as_deref().map_or_else(|| "null".into(), q)
}

/// Every string double-quoted: PyYAML reads an unquoted ISO date as a datetime,
/// and the Python model wants a str.
pub fn to_yaml(reg: &Registry) -> String {
    let mut y = String::from("projects:\n");
    if reg.projects.is_empty() {
        y = "projects: []\n".into();
    }
    for p in &reg.projects {
        y += &format!(
            "- name: {}\n  path: {}\n  status: {}\n",
            q(&p.name),
            q(&p.path),
            q(&p.status)
        );
        if let Some(since) = &p.missing_since {
            y += &format!("  missing_since: {}\n", q(since));
        }
        if p.stacks.is_empty() {
            y += "  stacks: []\n";
        } else {
            y += "  stacks:\n";
            for s in &p.stacks {
                y += &format!("  - {}\n", q(s));
            }
        }
        y += &format!(
            "  has_git: {}\n  has_claude_md: {}\n  last_commit: {}\n  description: {}\n  prd_path: {}\n",
            p.has_git,
            p.has_claude_md,
            q_opt(&p.last_commit),
            q(p.description.as_deref().unwrap_or("")),
            q_opt(&p.prd_path)
        );
    }
    y += &format!(
        "scan_path: {}\nlast_scan: {}\n",
        q_opt(&reg.scan_path),
        q_opt(&reg.last_scan)
    );
    y
}

const STACK_DETECTORS: [(&str, usize, &str); 10] = [
    ("*.xcodeproj", 3, "ios-swift"),
    ("project.yml", 2, "ios-swift"),
    ("build.gradle.kts", 3, "kotlin-android"),
    ("astro.config.*", 2, "astro-static"),
    ("wrangler.toml", 2, "cloudflare-workers"),
    ("wrangler.jsonc", 2, "cloudflare-workers"),
    ("pyproject.toml", 2, "python-ml"),
    ("Cargo.toml", 2, "rust-native"),
    ("Package.swift", 2, "ios-swift"),
    ("next.config.*", 2, "nextjs-supabase"),
];
const VENDORED: [&str; 4] = ["node_modules", ".next", "dist", "build"];

/// fnmatch with `*` only — all the detectors need.
fn glob(pattern: &str, name: &str) -> bool {
    match pattern.split_once('*') {
        None => pattern == name,
        Some((pre, post)) => {
            name.len() >= pre.len() + post.len() && name.starts_with(pre) && name.ends_with(post)
        }
    }
}

/// Every entry up to `max_depth` below root, never entering hidden or vendored dirs.
fn shallow_entries(root: &Path, max_depth: usize) -> Vec<(usize, PathBuf)> {
    fn walk(d: &Path, depth: usize, max: usize, out: &mut Vec<(usize, PathBuf)>) {
        let Ok(entries) = std::fs::read_dir(d) else {
            return;
        };
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            out.push((depth, e.path()));
            let real_dir = e.file_type().is_ok_and(|t| t.is_dir());
            if depth < max
                && real_dir
                && !name.starts_with('.')
                && !VENDORED.contains(&name.as_str())
            {
                walk(&e.path(), depth + 1, max, out);
            }
        }
    }
    let mut out = Vec::new();
    walk(root, 1, max_depth, &mut out);
    out
}

fn file_name(p: &Path) -> String {
    p.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

pub fn detect_stacks(root: &Path) -> Vec<String> {
    let entries = shallow_entries(root, 3);
    let mut detected: HashSet<&str> = HashSet::new();
    for (pattern, max_depth, stack) in STACK_DETECTORS {
        if entries
            .iter()
            .any(|(d, p)| *d <= max_depth && glob(pattern, &file_name(p)))
        {
            detected.insert(stack);
        }
    }
    let mut pkgs: Vec<&(usize, PathBuf)> = entries
        .iter()
        .filter(|(d, p)| *d <= 2 && file_name(p) == "package.json")
        .collect();
    pkgs.sort();
    let deps = pkgs.iter().find_map(|(_, p)| {
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).ok()?).ok()?;
        let mut keys: HashSet<String> = HashSet::new();
        for section in ["dependencies", "devDependencies"] {
            keys.extend(
                v.get(section)
                    .and_then(|s| s.as_object())
                    .into_iter()
                    .flatten()
                    .map(|(k, _)| k.clone()),
            );
        }
        Some(keys)
    });
    if let Some(deps) = deps
        && deps.contains("next")
    {
        detected.insert("nextjs-supabase");
        if deps.contains("ai") {
            detected.insert("nextjs-ai-agents");
        }
    }
    let fastapi = entries.iter().any(|(d, p)| {
        *d <= 2
            && file_name(p) == "pyproject.toml"
            && std::fs::read_to_string(p).is_ok_and(|t| t.to_lowercase().contains("fastapi"))
    });
    if detected.contains("python-ml") && fastapi {
        detected.remove("python-ml");
        detected.insert("python-api");
    }
    let mut out: Vec<String> = detected.into_iter().map(String::from).collect();
    out.sort();
    out
}

fn last_commit(root: &Path) -> Option<String> {
    let out = crate::git::run(
        root,
        &["log", "-1", "--format=%ci"],
        std::time::Duration::from_secs(5),
    )?;
    let s = String::from_utf8_lossy(&out).trim().to_string();
    (!s.is_empty()).then_some(s)
}

fn description(root: &Path) -> String {
    for f in ["CLAUDE.md", "README.md"] {
        if let Ok(text) = std::fs::read_to_string(root.join(f)) {
            let line = text
                .split('\n')
                .map(str::trim)
                .find(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with("---"));
            if let Some(l) = line {
                return l.chars().take(120).collect();
            }
        }
    }
    String::new()
}

/// A real git checkout: not hidden, `.git` a directory (a worktree's is a file).
/// Status of a checkout of someone else's code: kept in the registry, never indexed
/// unless named. Set when the checkout is first found; edit it by hand to override.
pub const FOREIGN: &str = "foreign";

/// Who "me" is, for telling own repositories from clones: author emails and the
/// GitHub owners (users, orgs) of own remotes. ~/.solo/identity.yaml or
/// $SOLOGRAPH_IDENTITY; without the file every new checkout counts as own.
#[derive(Debug, Deserialize, Default)]
pub struct Identity {
    #[serde(default)]
    pub emails: Vec<String>,
    #[serde(default)]
    pub owners: Vec<String>,
}

pub fn load_identity() -> Option<Identity> {
    let path = env_path("SOLOGRAPH_IDENTITY")
        .unwrap_or_else(|| home().join(".solo").join("identity.yaml"));
    let text = std::fs::read_to_string(&path).ok()?;
    match serde_yaml::from_str(&text) {
        Ok(id) => Some(id),
        Err(e) => {
            eprintln!("{}: {e}; every new checkout counts as own", path.display());
            None
        }
    }
}

/// What the ownership rule reads from a checkout.
#[derive(Debug, Default)]
pub struct RepoFacts {
    /// Commits authored by one of the identity's emails.
    pub mine: usize,
    pub total: usize,
    /// A remote named `upstream`: the usual mark of a fork.
    pub has_upstream: bool,
    /// The owner part of origin's URL (`github.com/<owner>/...`).
    pub origin_owner: Option<String>,
}

/// Someone else's code: a fifth or more of the commits are mine -> own, whatever the
/// remotes say; otherwise a fork, or an origin owned by someone not in the identity,
/// is foreign. No origin = local work, own.
pub fn is_foreign(f: &RepoFacts, id: &Identity) -> bool {
    if f.total > 0 && f.mine * 5 >= f.total {
        return false;
    }
    if f.has_upstream {
        return true;
    }
    f.origin_owner
        .as_ref()
        .is_some_and(|o| !id.owners.iter().any(|x| x.eq_ignore_ascii_case(o)))
}

fn owner_of(url: &str) -> Option<String> {
    let rest = url
        .split_once("://")
        .map(|(_, r)| r.split_once('/').map_or("", |(_, p)| p))
        .or_else(|| url.split_once(':').map(|(_, p)| p))?;
    let owner = rest.split('/').next()?.trim();
    (!owner.is_empty()).then(|| owner.to_string())
}

pub fn repo_facts(dir: &Path, id: &Identity) -> RepoFacts {
    let t = std::time::Duration::from_secs(20);
    let git = |args: &[&str]| {
        crate::git::run(dir, args, t)
            .map(|o| String::from_utf8_lossy(&o).into_owned())
            .unwrap_or_default()
    };
    let emails: Vec<String> = id.emails.iter().map(|e| e.to_lowercase()).collect();
    let log = git(&["log", "--format=%ae"]);
    let authors: Vec<&str> = log.lines().filter(|l| !l.is_empty()).collect();
    RepoFacts {
        mine: authors
            .iter()
            .filter(|a| emails.contains(&a.to_lowercase()))
            .count(),
        total: authors.len(),
        has_upstream: git(&["remote"]).lines().any(|r| r.trim() == "upstream"),
        origin_owner: owner_of(git(&["remote", "get-url", "origin"]).trim()),
    }
}

pub fn is_project_dir(p: &Path) -> bool {
    p.is_dir() && !file_name(p).starts_with('.') && p.join(".git").is_dir()
}

fn project_info(dir: &Path, status: &str) -> Project {
    Project {
        name: file_name(dir),
        path: dir.display().to_string(),
        status: status.into(),
        stacks: detect_stacks(dir),
        has_git: dir.join(".git").is_dir(),
        has_claude_md: dir.join("CLAUDE.md").is_file(),
        last_commit: last_commit(dir),
        description: Some(description(dir)),
        prd_path: None,
        missing_since: None,
    }
}

#[derive(Debug, Default)]
pub struct RefreshReport {
    pub added: Vec<String>,
    pub missing: Vec<String>,
    pub collisions: Vec<String>,
    /// Added with status `foreign`: listed, not indexed.
    pub foreign: Vec<String>,
    pub backup: Option<PathBuf>,
    pub total: usize,
}

const KEEP_BACKUPS: usize = 5;

/// $CODEGRAPH_SCAN_PATH, else the paths the registry recorded last time — the
/// nightly job runs with neither configured — else ~/startups/active.
pub fn resolve_scan_paths(env: Option<String>, recorded: Option<String>) -> Vec<PathBuf> {
    let raw = env
        .filter(|v| !v.is_empty())
        .or(recorded.filter(|v| !v.is_empty()))
        .unwrap_or_else(|| home().join("startups/active").display().to_string());
    raw.split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(expand)
        .collect()
}

/// Bring the registry up to date with the disk without losing what was put there.
pub fn refresh(path: &Path, scan_paths: Option<Vec<PathBuf>>) -> Result<RefreshReport> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let lock = std::fs::File::options()
        .create(true)
        .append(true)
        .open(path.with_extension("yaml.lock"))?;
    lock.lock()?;
    for _ in 0..3 {
        let before = revision(path)?;
        let existing = load(path)?.unwrap_or_default();
        if let Some(report) = refresh_once(path, scan_paths.clone(), before, existing)? {
            return Ok(report);
        }
    }
    anyhow::bail!(
        "registry changed repeatedly during refresh: {}",
        path.display()
    )
}

type Revision = Option<(std::time::SystemTime, u64)>;
fn revision(path: &Path) -> Result<Revision> {
    match std::fs::metadata(path) {
        Ok(m) => Ok(Some((m.modified()?, m.len()))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

fn refresh_once(
    path: &Path,
    scan_paths: Option<Vec<PathBuf>>,
    before: Revision,
    existing: Registry,
) -> Result<Option<RefreshReport>> {
    let scan_paths = scan_paths.unwrap_or_else(|| {
        resolve_scan_paths(
            std::env::var("CODEGRAPH_SCAN_PATH").ok(),
            existing.scan_path.clone(),
        )
    });
    let mut report = RefreshReport::default();
    let mut kept: Vec<Project> = Vec::new();
    for mut p in existing.projects {
        let d = PathBuf::from(&p.path);
        if !d.is_dir() {
            p.missing_since
                .get_or_insert_with(|| chrono::Utc::now().to_rfc3339());
            kept.push(p);
            continue;
        }
        let fresh = project_info(&d, &p.status);
        kept.push(Project {
            name: p.name,
            status: p.status,
            prd_path: p.prd_path,
            ..fresh
        });
    }
    let mut known_paths: HashSet<String> = kept.iter().map(|p| p.path.clone()).collect();
    let mut known_names: HashSet<String> = kept.iter().map(|p| p.name.clone()).collect();
    let identity = load_identity();
    for dir in &scan_paths {
        let Ok(entries) = std::fs::read_dir(dir) else {
            eprintln!("Scan path not found: {}", dir.display());
            continue;
        };
        let mut dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        dirs.sort();
        for d in dirs {
            let key = d.display().to_string();
            if known_paths.contains(&key) || !is_project_dir(&d) {
                continue;
            }
            let name = file_name(&d);
            if known_names.contains(&name) {
                if let Some(p) = kept
                    .iter_mut()
                    .find(|p| p.name == name && p.missing_since.is_some())
                {
                    *p = Project {
                        prd_path: p.prd_path.take(),
                        ..project_info(&d, &p.status)
                    };
                    known_paths.insert(key);
                    continue;
                }
                report.collisions.push(key);
                continue;
            }
            let foreign = identity
                .as_ref()
                .is_some_and(|id| is_foreign(&repo_facts(&d, id), id));
            kept.push(project_info(&d, if foreign { FOREIGN } else { "active" }));
            if foreign {
                report.foreign.push(name.clone());
            }
            known_paths.insert(key);
            known_names.insert(name.clone());
            report.added.push(name);
        }
    }
    if path.exists() {
        let stamp = chrono::Local::now().format("%Y%m%d-%H%M%S-%6f");
        let base = file_name(path);
        let backup = path.with_file_name(format!("{base}.{stamp}.bak"));
        std::fs::copy(path, &backup)?;
        report.backup = Some(backup);
        let mut olds: Vec<PathBuf> = std::fs::read_dir(path.parent().unwrap_or(Path::new(".")))?
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                file_name(p).starts_with(&format!("{base}.")) && file_name(p).ends_with(".bak")
            })
            .collect();
        olds.sort();
        let excess = olds.len().saturating_sub(KEEP_BACKUPS);
        for old in &olds[..excess] {
            if let Err(e) = std::fs::remove_file(old)
                && e.kind() != std::io::ErrorKind::NotFound
            {
                return Err(e.into());
            }
        }
    }
    report.missing = kept
        .iter()
        .filter(|p| p.missing_since.is_some() && p.status != EXCLUDED)
        .map(|p| p.name.clone())
        .collect();
    let reg = Registry {
        projects: kept,
        scan_path: Some(
            scan_paths
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join(","),
        ),
        last_scan: Some(
            chrono::Local::now()
                .format("%Y-%m-%dT%H:%M:%S%.6f")
                .to_string(),
        ),
    };
    // Written aside and renamed: a reader never sees a half-written registry,
    // which parsed as zero projects and pruned the whole portfolio.
    let tmp = path.with_extension(format!("yaml.{}.tmp", std::process::id()));
    std::fs::write(&tmp, to_yaml(&reg))?;
    if revision(path)? != before {
        std::fs::remove_file(tmp)?;
        return Ok(None);
    }
    std::fs::rename(&tmp, path)?;
    report.total = reg.projects.len();
    Ok(Some(report))
}

#[cfg(test)]
mod tests;
