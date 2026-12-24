//! The portfolio: every project in the registry, its packages, files and symbol
//! definitions, in one SQLite file. Port of portfolio.py, same schema.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use anyhow::Result;
use rusqlite::{Connection, TransactionBehavior, params};
use serde_json::{Map, Value, json};

use crate::deps::scan_deps;
use crate::fts::{mtime_of, round3};
use crate::paths::{env_path, home};
use crate::registry::Project;
use crate::scanner::{SymbolExtractor, has_symbols, ident_hash, ident_hashes, project_files};
use crate::text::{match_expression, split_identifier};

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS projects(
    name TEXT PRIMARY KEY, path TEXT, stacks TEXT, status TEXT,
    last_commit TEXT, description TEXT, scanned_at TEXT
);
CREATE TABLE IF NOT EXISTS packages(
    project TEXT NOT NULL, name TEXT NOT NULL, version TEXT, source TEXT NOT NULL,
    PRIMARY KEY (project, source, name)
);
CREATE INDEX IF NOT EXISTS packages_name ON packages(name);
CREATE TABLE IF NOT EXISTS files(
    id INTEGER PRIMARY KEY, project TEXT NOT NULL, path TEXT NOT NULL,
    lang TEXT, lines INTEGER, mtime REAL, size INTEGER, UNIQUE (project, path)
);
CREATE TABLE IF NOT EXISTS symbols(
    id INTEGER PRIMARY KEY, file_id INTEGER NOT NULL, name TEXT NOT NULL, kind TEXT, line INTEGER
);
CREATE TABLE IF NOT EXISTS registry_binding(id INTEGER PRIMARY KEY CHECK(id=1),path TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS symbols_exact ON symbols(lower(replace(name,'_','')));
CREATE INDEX IF NOT EXISTS symbols_file ON symbols(file_id);
CREATE VIRTUAL TABLE IF NOT EXISTS symbols_fts USING fts5(
    words, tokenize='unicode61 remove_diacritics 2'
);
";

/// What a repo map needs beyond the first schema, added to a store of any age:
/// `files.idents` (hashes of the identifiers a file mentions), a definition's
/// `depth` and `sig`, and `refs` (how many other files of its project mention the
/// name). A store from before has none of it, so every file is read again once.
const MAP_COLUMNS: [(&str, &str, &str); 4] = [
    ("files", "idents", "BLOB"),
    ("symbols", "depth", "INTEGER"),
    ("symbols", "sig", "TEXT"),
    ("symbols", "refs", "INTEGER"),
];
const SCHEMA_VERSION: i64 = 2;

fn migrate(db: &Connection) -> Result<()> {
    let version = |db: &Connection| db.query_row("PRAGMA user_version", [], |r| r.get::<_, i64>(0));
    if version(db)? >= SCHEMA_VERSION {
        return Ok(());
    }
    // Immediate, and asked again inside: two processes may open an old store at once.
    let tx = rusqlite::Transaction::new_unchecked(db, TransactionBehavior::Immediate)?;
    if version(&tx)? >= SCHEMA_VERSION {
        return Ok(());
    }
    // Version 0 has none of them: they are added and the version set in one transaction.
    if version(&tx)? < 1 {
        for (table, column, kind) in MAP_COLUMNS {
            tx.execute_batch(&format!("ALTER TABLE {table} ADD COLUMN {column} {kind}"))?;
        }
    }
    if version(&tx)? < 2 {
        tx.execute("UPDATE files SET mtime = NULL", [])?;
    }
    tx.pragma_update(None, "user_version", SCHEMA_VERSION)?;
    tx.commit()?;
    Ok(())
}

/// $SOLOGRAPH_PORTFOLIO_DB, else portfolio.db next to $CODEGRAPH_DB_PATH (~/.solo/).
pub fn default_db_path() -> PathBuf {
    if let Some(p) = env_path("SOLOGRAPH_PORTFOLIO_DB") {
        return p;
    }
    let graph =
        env_path("CODEGRAPH_DB_PATH").unwrap_or_else(|| home().join(".solo").join("codegraph.db"));
    graph
        .parent()
        .map_or_else(|| PathBuf::from("portfolio.db"), |d| d.join("portfolio.db"))
}

#[derive(Debug, Default)]
pub struct ScanReport {
    pub read: usize,
    pub unreadable: usize,
    pub unchanged: usize,
    pub removed: usize,
    pub symbols: usize,
}

pub struct Portfolio {
    pub db: Connection,
}

fn forget_files(db: &Connection, ids: &[i64]) -> Result<()> {
    for id in ids {
        db.execute(
            "DELETE FROM symbols_fts WHERE rowid IN (SELECT id FROM symbols WHERE file_id = ?)",
            [id],
        )?;
        db.execute("DELETE FROM symbols WHERE file_id = ?", [id])?;
        db.execute("DELETE FROM files WHERE id = ?", [id])?;
    }
    Ok(())
}

/// Set each definition's `refs`: the files of its project that mention the name,
/// less the files that define it. Counted from the stored identifier hashes, so a
/// scan that read one changed file does not read the others again.
fn count_references(db: &Connection, project: &str) -> Result<()> {
    // (id, hash of the name, refs as stored)
    let mut symbols: Vec<(i64, u32, Option<i64>)> = Vec::new();
    // Per name hash: how many files mention it, and the files that define it.
    let mut names: HashMap<u32, (i64, HashSet<i64>)> = HashMap::new();
    let mut stmt = db.prepare(
        "SELECT s.id, s.file_id, s.name, s.refs FROM symbols s JOIN files f ON f.id = s.file_id \
         WHERE f.project = ?",
    )?;
    let mut rows = stmt.query([project])?;
    while let Some(r) = rows.next()? {
        let h = ident_hash(r.get_ref(2)?.as_bytes()?);
        names.entry(h).or_default().1.insert(r.get(1)?);
        symbols.push((r.get(0)?, h, r.get(3)?));
    }
    let mut stmt =
        db.prepare("SELECT idents FROM files WHERE project = ? AND idents IS NOT NULL")?;
    let mut rows = stmt.query([project])?;
    while let Some(row) = rows.next()? {
        let blob = row.get_ref(0)?.as_blob()?;
        for h in blob.as_chunks::<4>().0 {
            let h = u32::from_le_bytes(*h);
            if let Some((mentions, _)) = names.get_mut(&h) {
                *mentions += 1;
            }
        }
    }
    let mut update = db.prepare("UPDATE symbols SET refs = ? WHERE id = ?")?;
    for (id, h, old) in &symbols {
        let (mentions, defined_in) = &names[h];
        let refs = (mentions - defined_in.len() as i64).max(0);
        if *old != Some(refs) {
            update.execute(params![refs, id])?;
        }
    }
    Ok(())
}

/// What every read answers for a name the store does not hold.
pub fn not_found(project: &str) -> String {
    format!("Project '{project}' not found.")
}

fn dir_key(path: &str) -> String {
    let parts: Vec<&str> = path.split('/').collect();
    match parts.len() {
        n if n >= 3 => format!("{}/{}/", parts[0], parts[1]),
        2 => format!("{}/", parts[0]),
        _ => "(root)".into(),
    }
}

impl Portfolio {
    pub fn open(path: Option<&Path>) -> Result<Self> {
        let path = path.map_or_else(default_db_path, Path::to_path_buf);
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let db = Connection::open(&path)?;
        db.busy_timeout(std::time::Duration::from_secs(30))?;
        db.pragma_update(None, "journal_mode", "WAL")?;
        db.execute_batch(SCHEMA)?;
        migrate(&db)?;
        Ok(Self { db })
    }

    /// A project's name as stored, found in any case; the exact spelling wins.
    pub fn resolve(&self, name: &str) -> Result<Option<String>> {
        use rusqlite::OptionalExtension;
        Ok(self
            .db
            .query_row(
                "SELECT name FROM projects WHERE name = ?1 OR lower(name) = lower(?1) \
                 ORDER BY name = ?1 DESC LIMIT 1",
                [name],
                |r| r.get(0),
            )
            .optional()?)
    }

    fn indexed(&self, name: &str) -> Result<String> {
        let exact = self
            .resolve(name)?
            .ok_or_else(|| anyhow::anyhow!(not_found(name)))?;
        if self.scanned_at(&exact)?.is_none() {
            anyhow::bail!("{exact}: not indexed")
        }
        Ok(exact)
    }

    fn scanned_at(&self, name: &str) -> Result<Option<String>> {
        Ok(self.db.query_row(
            "SELECT scanned_at FROM projects WHERE name=?",
            [name],
            |r| r.get(0),
        )?)
    }

    pub fn sync_projects(
        &mut self,
        entries: &[Project],
        registry: Option<&Path>,
        replace: bool,
    ) -> Result<Vec<String>> {
        let tx = self
            .db
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        if let Some(path) = registry {
            let canonical = path.canonicalize()?;
            let path = canonical.to_string_lossy();
            if !replace
                && tx.query_row(
                    "SELECT EXISTS(SELECT 1 FROM registry_binding WHERE path<>?)",
                    [path.as_ref()],
                    |r| r.get::<_, bool>(0),
                )?
            {
                anyhow::bail!(
                    "store belongs to another registry; use --replace-registry to switch to {path}"
                );
            }
            tx.execute(
                "INSERT OR REPLACE INTO registry_binding VALUES(1,?)",
                [path.as_ref()],
            )?;
        }
        let mut dropped = Vec::new();
        let listed: HashMap<_, _> = entries
            .iter()
            .map(|e| (e.name.as_str(), e.status.as_str()))
            .collect();
        let all: Vec<(String, Option<String>)> = tx
            .prepare("SELECT name,status FROM projects")?
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?;
        for (name, status) in all {
            let purge = match listed.get(name.as_str()).copied() {
                None | Some(crate::registry::EXCLUDED) => true,
                Some(crate::registry::FOREIGN) => {
                    status.as_deref() != Some(crate::registry::FOREIGN)
                }
                _ => false,
            };
            if purge {
                let ids: Vec<i64> = tx
                    .prepare("SELECT id FROM files WHERE project = ?")?
                    .query_map([&name], |r| r.get(0))?
                    .collect::<rusqlite::Result<_>>()?;
                forget_files(&tx, &ids)?;
                tx.execute("DELETE FROM packages WHERE project = ?", [&name])?;
                tx.execute("DELETE FROM projects WHERE name = ?", [&name])?;
                dropped.push(name);
            }
        }
        for e in entries
            .iter()
            .filter(|e| e.status != crate::registry::EXCLUDED)
        {
            let desc: String = e
                .description
                .as_deref()
                .unwrap_or("")
                .chars()
                .take(500)
                .collect();
            tx.execute(
                "INSERT INTO projects(name, path, stacks, status, last_commit, description) VALUES (?, ?, ?, ?, ?, ?) \
                 ON CONFLICT(name) DO UPDATE SET path = excluded.path, stacks = excluded.stacks, status = excluded.status, \
                 last_commit = excluded.last_commit, description = excluded.description",
                params![e.name, e.path, e.stacks.join(","), e.status, e.last_commit.clone().unwrap_or_default(), desc],
            )?;
        }
        tx.commit()?;
        Ok(dropped)
    }

    /// Bring one project's files, symbols and packages in line with the disk.
    pub fn scan_project(
        &mut self,
        name: &str,
        root: &Path,
        ex: &mut SymbolExtractor,
    ) -> Result<ScanReport> {
        let mut report = ScanReport::default();
        let tx = self
            .db
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let known: HashMap<String, (i64, Option<f64>, Option<i64>)> = tx
            .prepare("SELECT id, path, mtime, size FROM files WHERE project = ?")?
            .query_map([name], |r| {
                Ok((r.get::<_, String>(1)?, (r.get(0)?, r.get(2)?, r.get(3)?)))
            })?
            .collect::<rusqlite::Result<_>>()?;
        let mut seen: HashSet<String> = HashSet::new();
        let files = project_files(root)?;
        for fp in &files {
            let Some(lang) = fp
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(|n| crate::scanner::lang_of(crate::scanner::suffix(n)))
            else {
                continue;
            };

            let rel = fp
                .strip_prefix(root)
                .unwrap_or(fp)
                .to_string_lossy()
                .into_owned();
            seen.insert(rel.clone());
            let Ok(st) = std::fs::metadata(fp) else {
                report.unreadable += 1;
                continue;
            };
            let (mtime, size) = (mtime_of(&st), st.len() as i64);
            let prev = known.get(&rel);
            if let Some(&(_, pm, ps)) = prev
                && pm == Some(mtime)
                && ps == Some(size)
            {
                report.unchanged += 1;
                continue;
            }
            let Ok(source) = std::fs::read(fp) else {
                report.unreadable += 1;
                continue;
            };
            if let Some(&(id, _, _)) = prev {
                forget_files(&tx, &[id])?;
            }
            let lines = source.iter().filter(|&&c| c == b'\n').count() as i64 + 1;
            // Only code is asked who mentions a name: markup and config would add
            // a third to the store for references nobody ranks by.
            let (symbols, idents) = if has_symbols(lang) {
                let src = &source;
                (
                    ex.extract_source(src, lang),
                    Some(
                        ident_hashes(src)
                            .iter()
                            .flat_map(|h| h.to_le_bytes())
                            .collect::<Vec<u8>>(),
                    ),
                )
            } else {
                (Vec::new(), None)
            };
            tx.execute(
                "INSERT INTO files(project, path, lang, lines, mtime, size, idents) VALUES (?, ?, ?, ?, ?, ?, ?)",
                params![name, rel, lang, lines, mtime, size, idents],
            )?;
            let fid = tx.last_insert_rowid();
            for sym in &symbols {
                // A nested definition's line is never printed in a map.
                let sig = (sym.depth <= 1).then_some(&sym.sig);
                tx.execute(
                    "INSERT INTO symbols(file_id, name, kind, line, depth, sig) VALUES (?, ?, ?, ?, ?, ?)",
                    params![fid, sym.name, sym.kind, sym.line, sym.depth, sig],
                )?;
                let sid = tx.last_insert_rowid();
                let words = format!(
                    "{} {}",
                    split_identifier(&sym.name),
                    sym.name.to_lowercase()
                );
                tx.execute(
                    "INSERT INTO symbols_fts(rowid, words) VALUES (?, ?)",
                    params![sid, words],
                )?;
            }
            report.read += 1;
            report.symbols += symbols.len();
        }
        let gone: Vec<i64> = known
            .iter()
            .filter(|(k, _)| !seen.contains(*k))
            .map(|(_, v)| v.0)
            .collect();
        forget_files(&tx, &gone)?;
        report.removed = gone.len();
        if report.read > 0 || report.removed > 0 {
            count_references(&tx, name)?;
        }
        tx.execute("DELETE FROM packages WHERE project = ?", [name])?;
        for pkg in scan_deps(&files) {
            tx.execute(
                "INSERT OR REPLACE INTO packages(project, name, version, source) VALUES (?, ?, ?, ?)",
                params![name, pkg.name, pkg.version, pkg.source],
            )?;
        }
        let now = chrono::Utc::now()
            .format("%Y-%m-%dT%H:%M:%S+00:00")
            .to_string();
        tx.execute(
            "UPDATE projects SET scanned_at = ? WHERE name = ?",
            params![now, name],
        )?;
        tx.commit()?;
        Ok(report)
    }

    /// Definitions whose name contains the query's words, best first; an exact name wins.
    pub fn search_symbols(
        &self,
        query: &str,
        n: usize,
        project: Option<&str>,
        kind: Option<&str>,
    ) -> Result<Vec<Value>> {
        let resolved = project.map(|p| self.indexed(p)).transpose()?;
        let project = resolved.as_deref();
        if let Some(k) = kind
            && !matches!(k, "function" | "class" | "protocol")
        {
            anyhow::bail!("unknown kind {k}: expected function, class or protocol")
        }
        let words: Vec<String> = query
            .split_whitespace()
            .map(|w| {
                let s = split_identifier(w);
                if s.is_empty() { w.to_string() } else { s }
            })
            .collect();
        let words = words.join(" ");
        let expr = match_expression(&words);
        if expr.is_empty() {
            return Ok(Vec::new());
        }
        let columns = "s.id,s.name,s.kind,s.line,f.path,f.project,p.scanned_at";
        let joins = "JOIN files f ON f.id=s.file_id JOIN projects p ON p.name=f.project";
        let filters = "AND (?3 IS NULL OR f.project=?3) AND (?4 IS NULL OR s.kind=?4)";
        let mut exact_stmt = self.db.prepare(&format!(
            "SELECT {columns}, -1.0 FROM symbols s {joins}
             WHERE lower(replace(s.name,'_',''))=?1 {filters} LIMIT ?2"
        ))?;
        let mut fts = self.db.prepare(&format!(
            "SELECT {columns}, bm25(symbols_fts) AS rank FROM symbols_fts
             JOIN symbols s ON s.id=symbols_fts.rowid {joins}
             WHERE symbols_fts MATCH ?1 {filters} ORDER BY rank LIMIT ?2"
        ))?;
        let exact: String = query
            .chars()
            .filter(|c| !c.is_whitespace() && *c != '_')
            .collect::<String>()
            .to_lowercase();
        let limit = (n * 5).max(50) as i64;
        let mut order: Vec<i64> = Vec::new();
        let mut hits: HashMap<i64, (i32, Map<String, Value>)> = HashMap::new();
        let all_words = crate::text::all_terms(&words);
        for (m, tier) in [
            (exact.as_str(), -1),
            (all_words.as_str(), 0),
            (expr.as_str(), 1),
        ] {
            let (stmt, cap) = if tier < 0 {
                (&mut exact_stmt, n as i64)
            } else {
                (&mut fts, limit)
            };
            let rows = stmt.query_map(params![m, cap, project, kind], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Option<String>>(2)?,
                    r.get::<_, Option<i64>>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, String>(5)?,
                    r.get::<_, Option<String>>(6)?,
                    r.get::<_, f64>(7)?,
                ))
            })?;
            for row in rows {
                let (sid, name, k, line, path, proj, scanned_at, rank) = row?;
                if hits.contains_key(&sid) {
                    continue;
                }
                let boost = if name.replace('_', "").to_lowercase() == exact {
                    3.0
                } else {
                    1.0
                };
                let mut h = Map::new();
                h.insert("name".into(), json!(name));
                h.insert("kind".into(), json!(k));
                h.insert("scanned_at".into(), json!(scanned_at));
                h.insert("project".into(), json!(proj));
                h.insert("file".into(), json!(path));
                h.insert("line".into(), json!(line));
                h.insert("score".into(), json!(round3(-rank * boost)));
                hits.insert(sid, (tier, h));
                order.push(sid);
            }
            if hits.len() >= n {
                break;
            }
        }
        let mut ranked: Vec<(i32, Map<String, Value>)> = order
            .into_iter()
            .filter_map(|sid| hits.remove(&sid))
            .collect();
        let score = |h: &Map<String, Value>| h["score"].as_f64().unwrap_or(0.0);
        ranked.sort_by(|a, b| {
            a.0.cmp(&b.0).then(
                score(&b.1)
                    .partial_cmp(&score(&a.1))
                    .unwrap_or(std::cmp::Ordering::Equal),
            )
        });
        Ok(ranked
            .into_iter()
            .take(n)
            .map(|(_, h)| Value::Object(h))
            .collect())
    }

    /// Packages used by more than one project — or, given a name, every project using it.
    pub fn shared_packages(&self, package: Option<&str>) -> Result<Vec<Value>> {
        let map = |r: &rusqlite::Row| -> rusqlite::Result<Value> {
            let projects: String = r.get(2)?;
            let mut set: Vec<&str> = projects
                .split('|')
                .collect::<HashSet<_>>()
                .into_iter()
                .collect();
            set.sort_unstable();
            Ok(
                json!({"package": r.get::<_, String>(0)?, "source": r.get::<_, String>(1)?, "projects": set}),
            )
        };
        let rows: Vec<Value> = match package {
            Some(p) => self
                .db
                .prepare(
                    "SELECT name, source, group_concat(project, '|') FROM packages WHERE lower(name) LIKE ? \
                     GROUP BY name, source ORDER BY count(*) DESC, name",
                )?
                .query_map([format!("%{}%", p.to_lowercase())], map)?
                .collect::<rusqlite::Result<_>>()?,
            None => self
                .db
                .prepare(
                    "SELECT name, source, group_concat(project, '|') FROM packages GROUP BY name, source \
                     HAVING count(DISTINCT project) > 1 ORDER BY count(*) DESC, name",
                )?
                .query_map([], map)?
                .collect::<rusqlite::Result<_>>()?,
        };
        Ok(rows)
    }

    pub fn stats(&self) -> Result<Value> {
        let count = |sql: &str| -> Result<i64> { Ok(self.db.query_row(sql, [], |r| r.get(0))?) };
        let mut by_kind = Map::new();
        let mut stmt = self
            .db
            .prepare("SELECT kind, count(*) FROM symbols GROUP BY kind ORDER BY 2 DESC")?;
        for row in stmt.query_map([], |r| {
            Ok((r.get::<_, Option<String>>(0)?, r.get::<_, i64>(1)?))
        })? {
            let (k, n) = row?;
            by_kind.insert(k.unwrap_or_else(|| "null".into()), json!(n));
        }
        Ok(json!({
            "projects": count("SELECT count(*) FROM projects")?,
            "files": count("SELECT count(*) FROM files")?,
            "symbols": count("SELECT count(*) FROM symbols")?,
            "packages": count("SELECT count(DISTINCT name) FROM packages")?,
            "scanned_projects": count("SELECT count(*) FROM projects WHERE scanned_at IS NOT NULL")?,
            "symbols_by_kind": by_kind,
        }))
    }
}

mod explain;
pub mod map;
pub mod queries;

#[cfg(test)]
mod tests;
