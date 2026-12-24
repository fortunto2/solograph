//! The repo map: files with their top-level signatures, ranked by how well they
//! match a query and by how much of the project refers to what they define, cut
//! to a token budget. Built from the scan's own rows; no model takes part.
//!
//! Why it exists: on 20 hard "where is X" questions in a large repo (Dec 2026),
//! grep alone found 0.90-1.00 of the answers and a list of matching definitions
//! added nothing, while a map like this one took 1.9 tool calls off each question
//! (-40%) and a quarter of the tokens at equal recall.

use std::collections::HashMap;

use anyhow::Result;

use super::Portfolio;
use crate::text::{split_identifier, terms_of};

/// Tokens a map may take unless the caller says otherwise.
pub const DEFAULT_BUDGET: usize = 2700;
/// The smallest budget honoured: below it not even one file fits beside the header.
const MIN_BUDGET: usize = 200;
/// How much a file's references lift its query match: a file half the project
/// mentions (weight ~6) outranks an equal match nobody refers to about 2:1.
const REFERENCE_LIFT: f64 = 0.15;
/// A query word in the path counts this many times one in a definition's name: a
/// file named for the subject is where to look. On 16 questions with a known
/// answer in this repository the answer's mean reciprocal rank went 0.73 → 0.78
/// (0.84 at 3, not taken: one repository, questions asked module by module).
const PATH_LIFT: f64 = 2.0;
/// A file that holds only some of the query's words keeps this share of its match;
/// one that holds them all keeps this plus one.
const COVERAGE_FLOOR: f64 = 0.5;
/// Tokens kept for the header and the closing note, written when the counts are known.
const HEADER_ROOM: usize = 60;
/// No one file takes the map: each gets at most this share of the budget, so a
/// dozen files fit at least.
const FILE_SHARE: usize = 12;
/// Printed where the files that match the query end.
const DIVIDER: &str = "# no query match below: the most referred-to files\n";
/// More query terms than this are ignored: a term is one bit of a mask.
const MAX_TERMS: usize = 16;

/// Question words: they match `is_*` and `get_the_*` names, never the subject.
const STOP: &[&str] = &[
    "a", "an", "and", "are", "do", "does", "for", "how", "in", "is", "it", "of", "on", "or",
    "that", "the", "this", "to", "what", "where", "which", "with",
];

/// A token estimate that errs high: paths and signatures run near 3.5 bytes a
/// token, prose near 4.
pub fn tokens(text: &str) -> usize {
    (text.len() * 2).div_ceil(7)
}

#[derive(Debug, Clone)]
pub struct Def {
    pub name: String,
    pub kind: String,
    pub line: i64,
    pub depth: i64,
    pub sig: Option<String>,
    pub refs: i64,
}

#[derive(Debug, Clone)]
pub struct File {
    pub project: String,
    pub path: String,
    pub defs: Vec<Def>,
}

/// One query word: its stem, and whether a longer word starting with it matches.
#[derive(Debug, Clone, PartialEq)]
pub struct Term {
    stem: String,
    prefix: bool,
}

impl Term {
    fn hits(&self, word: &str) -> bool {
        if self.prefix {
            word.starts_with(&self.stem)
        } else {
            word == self.stem
        }
    }
}

/// The query's words as terms: identifiers split, question words dropped, stemmed.
pub fn query_terms(query: &str) -> Vec<Term> {
    let mut out: Vec<Term> = Vec::new();
    for word in query.split_whitespace() {
        let split = split_identifier(word);
        let words = if split.is_empty() {
            word.to_lowercase()
        } else {
            split
        };
        for w in words.split_whitespace().filter(|w| !STOP.contains(w)) {
            for (stem, expr) in terms_of(w) {
                let t = Term {
                    stem,
                    prefix: expr.ends_with('*'),
                };
                if !out.contains(&t) && out.len() < MAX_TERMS {
                    out.push(t);
                }
            }
        }
    }
    out
}

fn mask(words: &str, terms: &[Term]) -> u32 {
    let mut m = 0;
    for w in words.split_whitespace() {
        for (i, t) in terms.iter().enumerate() {
            if t.hits(w) {
                m |= 1 << i;
            }
        }
    }
    m
}

fn path_words(path: &str) -> String {
    path.split(|c: char| !c.is_alphanumeric())
        .map(split_identifier)
        .collect::<Vec<_>>()
        .join(" ")
}

/// A file's place in the map.
#[derive(Debug, Clone)]
pub struct Ranked {
    pub file: usize,
    /// Query match lifted by references; 0 when the file matches no term.
    pub score: f64,
    /// ln(1 + references to its top-level definitions).
    pub weight: f64,
    /// Per definition, the weight of the query terms its name holds.
    def_match: Vec<f64>,
}

/// Files that match the query best first, then the rest by references. A file
/// with neither a match nor a definition has nothing to show and is left out.
pub fn rank(files: &[File], terms: &[Term]) -> Vec<Ranked> {
    // A name defined in several files of a project shares its references among them.
    let mut definers: HashMap<(&str, &str), f64> = HashMap::new();
    for f in files {
        for d in f.defs.iter().filter(|d| d.depth == 0) {
            *definers.entry((&f.project, &d.name)).or_insert(0.0) += 1.0;
        }
    }
    // Per file: the terms its path holds, the terms its names hold, and each name's own.
    let masks: Vec<(u32, u32, Vec<u32>)> = files
        .iter()
        .map(|f| {
            let defs: Vec<u32> = if terms.is_empty() {
                vec![0; f.defs.len()]
            } else {
                f.defs
                    .iter()
                    .map(|d| mask(&split_identifier(&d.name), terms))
                    .collect()
            };
            let named = defs.iter().fold(0, |a, m| a | m);
            (mask(&path_words(&f.path), terms), named, defs)
        })
        .collect();
    // Rarer terms weigh more; a term no file holds weighs nothing.
    let mut df = vec![0usize; terms.len()];
    for (path, named, _) in &masks {
        for (i, n) in df.iter_mut().enumerate() {
            *n += ((path | named) >> i & 1) as usize;
        }
    }
    let idf: Vec<f64> = df
        .iter()
        .map(|&n| match n {
            0 => 0.0,
            n => (1.0 + files.len() as f64 / n as f64).ln(),
        })
        .collect();
    let sum = |m: u32| -> f64 {
        (0..terms.len())
            .filter(|i| m >> i & 1 == 1)
            .map(|i| idf[i])
            .sum()
    };
    let all: f64 = idf.iter().sum();
    let mut out: Vec<Ranked> = Vec::new();
    for (i, f) in files.iter().enumerate() {
        let (path, named, defs) = &masks[i];
        let def_match: Vec<f64> = defs.iter().map(|&m| sum(m)).collect();
        // One name holding the words together beats the same words scattered.
        let best = def_match.iter().copied().fold(0.0, f64::max);
        let covered = if all > 0.0 {
            sum(path | named) / all
        } else {
            0.0
        };
        let matched = (PATH_LIFT * sum(*path) + sum(*named) + best) * (COVERAGE_FLOOR + covered);
        let refs: f64 = f
            .defs
            .iter()
            .filter(|d| d.depth == 0)
            .map(|d| d.refs as f64 / definers[&(f.project.as_str(), d.name.as_str())])
            .sum();
        let weight = (1.0 + refs).ln();
        if matched > 0.0 || !f.defs.is_empty() {
            out.push(Ranked {
                file: i,
                score: matched * (1.0 + REFERENCE_LIFT * weight),
                weight,
                def_match,
            });
        }
    }
    let key = |r: &Ranked| (&files[r.file].project, &files[r.file].path);
    out.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then(b.weight.total_cmp(&a.weight))
            .then(key(a).cmp(&key(b)))
    });
    out
}

/// One file's lines: its path, then `line: signature` for each top-level
/// definition and each method the query names, as many as `room` tokens hold.
/// The ones kept are those the query names, then the most referred to.
fn block(f: &File, r: &Ranked, title: &str, room: usize) -> String {
    let mut shown: Vec<usize> = (0..f.defs.len())
        .filter(|&i| f.defs[i].depth == 0 || (f.defs[i].depth == 1 && r.def_match[i] > 0.0))
        .collect();
    // An HCL block's two labels are two definitions on one line: print it once.
    shown.dedup_by_key(|i| f.defs[*i].line);
    shown.sort_by(|&a, &b| {
        r.def_match[b]
            .total_cmp(&r.def_match[a])
            .then(f.defs[b].refs.cmp(&f.defs[a].refs))
            .then(f.defs[a].line.cmp(&f.defs[b].line))
    });
    let more = |n: usize| format!("  … +{n} more\n");
    let mut used = tokens(title) + 1;
    let mut kept: Vec<(i64, String)> = Vec::new();
    for (n, &i) in shown.iter().enumerate() {
        let d = &f.defs[i];
        let sig = match d.sig.as_deref() {
            Some(s) if !s.is_empty() => s.to_string(),
            _ => format!("{} {}", d.kind, d.name),
        };
        let pad = if d.depth == 0 { "  " } else { "    " };
        let line = format!("{pad}{}: {sig}\n", d.line);
        let rest = shown.len() - n - 1;
        let tail = if rest > 0 { tokens(&more(rest)) } else { 0 };
        if used + tokens(&line) + tail > room {
            break;
        }
        used += tokens(&line);
        kept.push((d.line, line));
    }
    kept.sort_by_key(|k| k.0);
    let mut out = format!("{title}\n");
    out.extend(kept.iter().map(|k| k.1.as_str()));
    if kept.len() < shown.len() {
        out.push_str(&more(shown.len() - kept.len()));
    }
    out
}

/// The map as text, within `budget` tokens. `project` names the one project the
/// files are from, None when they are from several (each path then says which).
pub fn render(
    files: &[File],
    ranked: &[Ranked],
    query: &str,
    project: Option<&str>,
    budget: usize,
) -> String {
    let budget = budget.max(MIN_BUDGET);
    let mut left = budget - HEADER_ROOM;
    let per_file = (budget / FILE_SHARE).max(100);
    let matched = ranked.iter().filter(|r| r.score > 0.0).count();
    let mut body = String::new();
    let mut shown = 0;
    for (n, r) in ranked.iter().enumerate() {
        let f = &files[r.file];
        let title = if project.is_some() {
            f.path.clone()
        } else {
            format!("{}: {}", f.project, f.path)
        };
        let divider = if n > 0 && n == matched { DIVIDER } else { "" };
        let divided = tokens(divider);
        if tokens(&title) + divided + 12 > left {
            break;
        }
        let b = block(f, r, &title, left.min(per_file) - divided);
        left = left.saturating_sub(tokens(&b) + divided);
        body.push_str(divider);
        body.push_str(&b);
        shown += 1;
    }
    let scope = project.unwrap_or("all projects");
    let asked = if query.trim().is_empty() {
        String::new()
    } else {
        format!(", {matched} match \"{}\"", query.trim())
    };
    let header = format!(
        "# map of {scope}: {shown} of {} files{asked}, best first; each line is `line: signature`\n",
        files.len()
    );
    let note = if shown < ranked.len() {
        format!(
            "# cut at ~{budget} tokens ({} more files): narrow the query or raise the budget\n",
            ranked.len() - shown
        )
    } else {
        String::new()
    };
    format!("{header}{body}{note}")
}

/// The files a map lists, as (project, path): what the usage log records.
pub fn listed(map: &str) -> Vec<(String, String)> {
    let scope = map
        .strip_prefix("# map of ")
        .and_then(|h| h.split_once(": "))
        .map_or("", |(s, _)| s);
    map.lines()
        .filter(|l| !l.is_empty() && !l.starts_with(['#', ' ']))
        .map(|l| match l.split_once(": ") {
            Some((project, path)) if scope == "all projects" => (project.into(), path.into()),
            _ => (scope.into(), l.into()),
        })
        .collect()
}

impl Portfolio {
    /// The repo map for `query` (empty: the most referred-to files) over one
    /// project, or over every project when `project` is None.
    pub fn repo_map(&self, query: &str, project: Option<&str>, budget: usize) -> Result<String> {
        let project = project.map(|p| self.indexed(p)).transpose()?;
        let scope = if project.is_some() {
            " WHERE f.project = ?1"
        } else {
            ""
        };
        // A store scanned before maps has no depth, sig or refs: every definition
        // then counts as top-level, shown as `kind name`, until the next scan.
        let mut stmt = self.db.prepare(&format!(
            "SELECT f.id, f.project, f.path, s.name, s.kind, s.line, s.depth, s.sig, s.refs \
             FROM files f LEFT JOIN symbols s ON s.file_id = f.id{scope} ORDER BY f.id, s.id"
        ))?;
        let mut rows = stmt.query(rusqlite::params_from_iter(project.iter()))?;
        let mut files: Vec<File> = Vec::new();
        let mut last: Option<i64> = None;
        while let Some(r) = rows.next()? {
            let id: i64 = r.get(0)?;
            if last != Some(id) {
                last = Some(id);
                files.push(File {
                    project: r.get(1)?,
                    path: r.get(2)?,
                    defs: Vec::new(),
                });
            }
            // A file with no definitions comes as one row of NULLs.
            let Some(name) = r.get::<_, Option<String>>(3)? else {
                continue;
            };
            files.last_mut().expect("pushed above").defs.push(Def {
                name,
                kind: r.get::<_, Option<String>>(4)?.unwrap_or_default(),
                line: r.get::<_, Option<i64>>(5)?.unwrap_or(0),
                depth: r.get::<_, Option<i64>>(6)?.unwrap_or(0),
                sig: r.get(7)?,
                refs: r.get::<_, Option<i64>>(8)?.unwrap_or(0),
            });
        }
        // By line here, not in the query: there it costs a temporary B-tree over
        // every row (65 of 360 ms for all projects); ties keep the order of ids.
        for f in &mut files {
            f.defs.sort_by_key(|d| d.line);
        }
        let terms = query_terms(query);
        let ranked = rank(&files, &terms);
        let stamp = match project.as_deref() {
            Some(p) => self.scanned_at(p)?.map(|s| format!(", scanned_at {s}")),
            None => self
                .db
                .query_row("SELECT min(scanned_at) FROM projects", [], |r| {
                    r.get::<_, Option<String>>(0)
                })?
                .map(|s| format!(", oldest scanned_at {s}")),
        }
        .unwrap_or_default();
        let mut map = render(
            &files,
            &ranked,
            query,
            project.as_deref(),
            budget.saturating_sub(tokens(&stamp)),
        );
        if let Some(end) = map.find('\n') {
            map.insert_str(end, &stamp);
        }
        Ok(map)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn def(name: &str, line: i64, depth: i64, refs: i64) -> Def {
        Def {
            name: name.into(),
            kind: "function".into(),
            line,
            depth,
            sig: Some(format!("def {name}():")),
            refs,
        }
    }

    fn file(path: &str, defs: Vec<Def>) -> File {
        File {
            project: "video".into(),
            path: path.into(),
            defs,
        }
    }

    fn paths<'a>(files: &'a [File], ranked: &[Ranked]) -> Vec<&'a str> {
        ranked.iter().map(|r| files[r.file].path.as_str()).collect()
    }

    #[test]
    fn question_words_are_dropped_and_identifiers_split() {
        let stems: Vec<String> = query_terms("where is the MontageProfile rendering")
            .into_iter()
            .map(|t| t.stem)
            .collect();
        assert_eq!(stems, ["montag", "profil", "render"]);
    }

    #[test]
    fn a_match_ranks_first_and_references_break_the_tie() {
        let files = [
            file("src/util.py", vec![def("slugify", 1, 0, 40)]),
            file("src/render_old.py", vec![def("render_frame", 1, 0, 0)]),
            file(
                "src/render.py",
                vec![def("render_frame", 1, 0, 0), def("Canvas", 9, 0, 12)],
            ),
            file("notes.yaml", vec![]),
        ];
        let ranked = rank(&files, &query_terms("render frame"));
        assert_eq!(
            paths(&files, &ranked),
            ["src/render.py", "src/render_old.py", "src/util.py"],
            "equal matches: the file others refer to first; no match: by references; \
             nothing to show: left out"
        );
        assert!(ranked[1].score > 0.0 && ranked[2].score == 0.0);
    }

    #[test]
    fn all_words_in_one_name_beat_the_words_scattered() {
        let files = [
            file(
                "a.py",
                vec![def("montage", 1, 0, 0), def("profile", 2, 0, 0)],
            ),
            file("b.py", vec![def("resolve_montage_profile", 1, 0, 0)]),
            file("c.py", vec![def("montage_cut", 1, 0, 0)]),
        ];
        let ranked = rank(&files, &query_terms("montage profile"));
        assert_eq!(paths(&files, &ranked), ["b.py", "a.py", "c.py"]);
    }

    #[test]
    fn a_path_matches_without_any_definition() {
        let files = [
            file("deploy/docker-compose.yml", vec![]),
            file("src/app.py", vec![def("main", 1, 0, 3)]),
        ];
        let ranked = rank(&files, &query_terms("docker compose"));
        assert_eq!(paths(&files, &ranked)[0], "deploy/docker-compose.yml");
    }

    #[test]
    fn a_method_is_shown_only_when_the_query_names_it() {
        let files = [file(
            "src/store.py",
            vec![
                def("Store", 1, 0, 5),
                def("save_draft", 2, 1, 0),
                def("close", 7, 1, 0),
            ],
        )];
        let map = |q: &str| {
            render(
                &files,
                &rank(&files, &query_terms(q)),
                q,
                Some("video"),
                3000,
            )
        };
        assert_eq!(
            map("save draft"),
            "# map of video: 1 of 1 files, 1 match \"save draft\", best first; each line is `line: signature`\n\
             src/store.py\n  1: def Store():\n    2: def save_draft():\n"
        );
        assert!(!map("").contains("save_draft"), "{}", map(""));
    }

    #[test]
    fn the_map_stays_within_its_budget_and_says_what_it_cut() {
        let files: Vec<File> = (0..200)
            .map(|i| {
                let defs = (0..40)
                    .map(|j| def(&format!("handler_{i}_{j}"), j + 1, 0, j))
                    .collect();
                file(&format!("src/module_{i}/handlers.py"), defs)
            })
            .collect();
        for budget in [300, 1000, 3000] {
            let map = render(&files, &rank(&files, &[]), "", Some("video"), budget);
            assert!(tokens(&map) <= budget, "{} > {budget}", tokens(&map));
            assert!(
                tokens(&map) > budget * 7 / 10,
                "budget {budget} left unused: {}",
                tokens(&map)
            );
            assert!(
                map.contains("more files): narrow the query or raise the budget"),
                "{map}"
            );
        }
        // Within a file the most referred-to definitions survive, in line order.
        let map = render(&files, &rank(&files, &[]), "", Some("video"), 300);
        assert!(
            map.contains("handler_0_39") && !map.contains("handler_0_0()"),
            "{map}"
        );
        assert!(map.contains("… +"), "{map}");
    }

    #[test]
    fn the_listed_files_are_read_back_for_the_usage_log() {
        let one = "# map of video: 2 of 9 files, best first; x\nsrc/a.py\n  1: def a():\n# no query match below\nsrc/b.py\n";
        let pairs = |m: &str| -> Vec<String> {
            listed(m)
                .into_iter()
                .map(|(p, f)| format!("{p} {f}"))
                .collect()
        };
        assert_eq!(pairs(one), ["video src/a.py", "video src/b.py"]);
        let all = "# map of all projects: 1 of 9 files\nvideo: src/a.py\n  1: def a():\n";
        assert_eq!(pairs(all), ["video src/a.py"]);
    }
}
