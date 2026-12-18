//! A project's source files and the definitions in them. Port of
//! scanner/code.py: same file universe (git-tracked, same skip rules), same
//! tree-sitter queries on the same grammar versions.

use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};

use streaming_iterator::StreamingIterator;
use tree_sitter::{Language, Parser, Query, QueryCursor};

/// Extension (with the dot) → language name, as LANG_MAP.
pub fn lang_of(ext: &str) -> Option<&'static str> {
    Some(match ext {
        ".py" => "python",
        ".php" | ".inc" => "php",
        ".tf" | ".hcl" => "hcl",
        ".js" | ".mjs" | ".cjs" => "javascript",
        ".html" | ".htm" => "html",
        ".css" | ".scss" => "css",
        ".yml" | ".yaml" => "yaml",
        ".sh" | ".bash" => "bash",
        ".sql" => "sql",
        ".toml" => "toml",
        ".swift" => "swift",
        ".ts" => "typescript",
        ".tsx" => "tsx",
        ".kt" => "kotlin",
        ".rs" => "rust",
        ".go" => "go",
        ".java" => "java",
        ".rb" => "ruby",
        ".c" | ".h" => "c",
        ".cpp" | ".cc" | ".cxx" | ".hpp" => "cpp",
        _ => return None,
    })
}

const EXTENSIONS: &[&str] = &[
    ".py", ".php", ".inc", ".tf", ".hcl", ".js", ".mjs", ".cjs", ".html", ".htm", ".css", ".scss",
    ".yml", ".yaml", ".sh", ".bash", ".sql", ".toml", ".swift", ".ts", ".tsx", ".kt", ".rs", ".go",
    ".java", ".rb", ".c", ".h", ".cpp", ".cc", ".cxx", ".hpp",
];

const SKIP_DIRS: &[&str] = &[
    ".git",
    ".claude",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "__pycache__",
    ".build",
    "target",
    "DerivedData",
    "build",
    ".next",
    "dist",
    ".output",
    ".gradle",
    "Pods",
    ".eggs",
    ".tox",
    ".turbo",
    ".vercel",
    ".wrangler",
    "coverage",
    ".nyc_output",
    "htmlcov",
    ".pytest_cache",
    "samples",
    "Samples",
    "examples",
    "Examples",
    "react-samples",
    "vendor",
    "third_party",
    "third-party",
    "generated",
    ".cache",
    ".parcel-cache",
    ".swc",
    ".idea",
    ".vscode",
];
const SKIP_FILES: [&str; 2] = [".DS_Store", "package-lock.json"];
const SKIP_SUFFIXES: [&str; 2] = [".map", ".lock"];
const SKIP_MARKERS: [&str; 5] = [".min.", ".bundle.", "-min.", ".pack.", "-lock."];

/// Python's `Path.suffix`: the last dot-suffix of the name, "" for dotfiles.
pub fn suffix(name: &str) -> &str {
    match name.rfind('.') {
        Some(0) | None => "",
        Some(i) if i == name.len() - 1 => "",
        Some(i) => &name[i..],
    }
}

fn skipped_dir(path: &Path) -> bool {
    path.components().any(|c| match c {
        Component::Normal(s) => {
            let s = s.to_string_lossy();
            SKIP_DIRS.contains(&s.as_ref())
        }
        _ => false,
    })
}

pub fn is_skipped_file(name: &str) -> bool {
    SKIP_FILES.contains(&name)
        || SKIP_SUFFIXES.iter().any(|s| name.ends_with(s))
        || SKIP_MARKERS.iter().any(|m| name.contains(m))
}

/// Judged on the path inside the project: a project that itself lives under a
/// `build/` or `env/` folder was indexed as empty (review, 28 Oct 2026).
fn keep(root: &Path, fp: &Path) -> bool {
    let name = fp.file_name().unwrap_or_default().to_string_lossy();
    let inside = fp.strip_prefix(root).unwrap_or(fp);
    !skipped_dir(inside) && !is_skipped_file(&name) && fp.is_file()
}

/// The files git tracks, or None when it is not a checkout. Each path once: mid-
/// merge, a conflicted path is listed once per stage, and the second copy failed
/// the scan on UNIQUE(project, path).
fn tracked_files(root: &Path) -> Option<Vec<PathBuf>> {
    let out = crate::git::run(
        root,
        &["ls-files", "-z", "--deduplicate"],
        std::time::Duration::from_secs(60),
    )?;
    let text = String::from_utf8_lossy(&out);
    Some(
        text.split('\0')
            .filter(|n| !n.is_empty())
            .map(|n| root.join(n))
            .collect(),
    )
}

/// (path, language) for every source file in a project, git-tracked when possible.
pub fn project_files(root: &Path) -> Vec<(PathBuf, &'static str)> {
    if let Some(tracked) = tracked_files(root) {
        return tracked
            .into_iter()
            .filter_map(|fp| {
                let name = fp.file_name()?.to_string_lossy().into_owned();
                let lang = lang_of(suffix(&name))?;
                keep(root, &fp).then_some((fp, lang))
            })
            .collect();
    }
    let mut all = Vec::new();
    walk(root, &mut all);
    let mut out = Vec::new();
    for ext in EXTENSIONS {
        for fp in &all {
            let name = fp.file_name().unwrap_or_default().to_string_lossy();
            if name.ends_with(ext) && keep(root, fp) {
                out.push((fp.clone(), lang_of(ext).unwrap_or("text")));
            }
        }
    }
    out
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<_> = entries.flatten().collect();
    paths.sort_by_key(|e| e.path());
    for e in paths {
        let Ok(ft) = e.file_type() else { continue };
        if ft.is_dir() && !SKIP_DIRS.contains(&e.file_name().to_string_lossy().as_ref()) {
            walk(&e.path(), out);
        } else if !ft.is_dir() {
            out.push(e.path());
        }
    }
}

const QUERIES: [(&str, &str); 16] = [
    (
        "python",
        "(function_definition name: (identifier) @func.def)\n(class_definition name: (identifier) @class.def)",
    ),
    (
        "swift",
        "(function_declaration name: (simple_identifier) @func.def)\n(class_declaration name: (type_identifier) @class.def)\n(protocol_declaration name: (type_identifier) @protocol.def)",
    ),
    (
        "typescript",
        "(function_declaration name: (identifier) @func.def)\n(method_definition name: (property_identifier) @func.def)\n(class_declaration name: (type_identifier) @class.def)\n(variable_declarator name: (identifier) @func.def value: (arrow_function))",
    ),
    (
        "kotlin",
        "(function_declaration (identifier) @func.def)\n(class_declaration (identifier) @class.def)\n(object_declaration (identifier) @class.def)",
    ),
    (
        "rust",
        "(function_item name: (identifier) @func.def)\n(struct_item name: (type_identifier) @class.def)\n(enum_item name: (type_identifier) @class.def)\n(trait_item name: (type_identifier) @protocol.def)",
    ),
    (
        "go",
        "(function_declaration name: (identifier) @func.def)\n(method_declaration name: (field_identifier) @func.def)\n(type_declaration (type_spec name: (type_identifier) @class.def))",
    ),
    (
        "java",
        "(method_declaration name: (identifier) @func.def)\n(class_declaration name: (identifier) @class.def)\n(interface_declaration name: (identifier) @protocol.def)\n(enum_declaration name: (identifier) @class.def)",
    ),
    (
        "ruby",
        "(method name: (identifier) @func.def)\n(class name: (constant) @class.def)\n(module name: (constant) @class.def)",
    ),
    (
        "c",
        "(function_definition declarator: (function_declarator declarator: (identifier) @func.def))\n(struct_specifier name: (type_identifier) @class.def)\n(enum_specifier name: (type_identifier) @class.def)",
    ),
    (
        "cpp",
        "(function_definition declarator: (function_declarator declarator: (identifier) @func.def))\n(class_specifier name: (type_identifier) @class.def)\n(struct_specifier name: (type_identifier) @class.def)\n(enum_specifier name: (type_identifier) @class.def)",
    ),
    (
        "php",
        "(function_definition name: (name) @func.def)\n(method_declaration name: (name) @func.def)\n(class_declaration name: (name) @class.def)\n(interface_declaration name: (name) @class.def)\n(trait_declaration name: (name) @class.def)",
    ),
    ("hcl", "(block (string_lit) @class.def)"),
    ("bash", "(function_definition name: (word) @func.def)"),
    (
        "sql",
        "(create_table (object_reference name: (identifier) @class.def))\n(create_view (object_reference name: (identifier) @class.def))\n(create_function (object_reference name: (identifier) @func.def))",
    ),
    (
        "javascript",
        "(function_declaration name: (identifier) @func.def)\n(method_definition name: (property_identifier) @func.def)\n(class_declaration name: (identifier) @class.def)\n(variable_declarator name: (identifier) @func.def value: (arrow_function))",
    ),
    ("tsx", ""),
];

fn grammar(lang: &str) -> Option<Language> {
    Some(match lang {
        "python" => tree_sitter_python::LANGUAGE.into(),
        "swift" => tree_sitter_swift::LANGUAGE.into(),
        "typescript" => tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into(),
        "tsx" => tree_sitter_typescript::LANGUAGE_TSX.into(),
        "kotlin" => tree_sitter_kotlin_ng::LANGUAGE.into(),
        "rust" => tree_sitter_rust::LANGUAGE.into(),
        "go" => tree_sitter_go::LANGUAGE.into(),
        "java" => tree_sitter_java::LANGUAGE.into(),
        "ruby" => tree_sitter_ruby::LANGUAGE.into(),
        "c" => tree_sitter_c::LANGUAGE.into(),
        "cpp" => tree_sitter_cpp::LANGUAGE.into(),
        // language_php parses whole .php files, text outside <?php ?> included.
        "php" => tree_sitter_php::LANGUAGE_PHP.into(),
        "hcl" => tree_sitter_hcl::LANGUAGE.into(),
        "javascript" => tree_sitter_javascript::LANGUAGE.into(),
        "bash" => tree_sitter_bash::LANGUAGE.into(),
        "sql" => tree_sitter_sequel::LANGUAGE.into(),
        _ => return None,
    })
}

pub fn has_symbols(lang: &str) -> bool {
    QUERIES.iter().any(|(l, _)| *l == lang)
}

#[derive(Debug, Clone, PartialEq)]
pub struct Symbol {
    pub name: String,
    pub kind: &'static str,
    pub line: i64,
    /// How many other definitions enclose this one, capped at 2: 0 is top-level,
    /// 1 a method of a top-level class.
    pub depth: i64,
    /// The source line the name is on, trimmed: what a repo map prints.
    pub sig: String,
}

/// A signature line longer than this is cut: one minified line must not fill a map.
const SIG_CHARS: usize = 120;

fn signature(source: &[u8], at: usize) -> String {
    // Looked for within a window: in a minified file the line is the whole file,
    // and scanning it once per definition is quadratic.
    let lo = at.saturating_sub(4 * SIG_CHARS);
    let hi = (at + 4 * SIG_CHARS).min(source.len());
    let start = source[lo..at]
        .iter()
        .rposition(|&b| b == b'\n')
        .map_or(lo, |i| lo + i + 1);
    let end = source[at..hi]
        .iter()
        .position(|&b| b == b'\n')
        .map_or(hi, |i| at + i);
    let line = String::from_utf8_lossy(&source[start..end]);
    let line = line.trim().trim_end_matches('{').trim_end();
    line.chars().take(SIG_CHARS).collect()
}

/// For each byte range, how many of the others strictly contain it (capped at 2).
fn depths(ranges: &[(usize, usize)]) -> Vec<i64> {
    let mut order: Vec<usize> = (0..ranges.len()).collect();
    order.sort_by_key(|&i| (ranges[i].0, std::cmp::Reverse(ranges[i].1)));
    let mut out = vec![0; ranges.len()];
    let mut open: Vec<(usize, usize)> = Vec::new();
    for i in order {
        let r = ranges[i];
        while open.last().is_some_and(|o| o.1 <= r.0) {
            open.pop();
        }
        // Two names of one definition (an HCL block's labels) share a range: siblings.
        let inside = open.iter().filter(|o| **o != r && o.1 >= r.1).count();
        out[i] = inside.min(2) as i64;
        open.push(r);
    }
    out
}

/// Files above this size give no identifiers: generated or data, and their blob
/// would outweigh the rest of the project's.
const IDENT_MAX_BYTES: usize = 1 << 20;

/// FNV-1a, 32 bits: stable across builds, which std's hasher does not promise.
pub fn ident_hash(name: &[u8]) -> u32 {
    name.iter().fold(0x811c_9dc5u32, |h, &b| {
        (h ^ u32::from(b)).wrapping_mul(0x0100_0193)
    })
}

/// The distinct identifiers a file mentions (`[A-Za-z_][A-Za-z0-9_]*`, three
/// characters or more), as sorted hashes: what reference counts are made from
/// without re-reading the file.
pub fn ident_hashes(source: &[u8]) -> Vec<u32> {
    if source.len() > IDENT_MAX_BYTES {
        return Vec::new();
    }
    let word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut out = Vec::new();
    let mut i = 0;
    while i < source.len() {
        if !word(source[i]) {
            i += 1;
            continue;
        }
        let end = source[i..]
            .iter()
            .position(|&b| !word(b))
            .map_or(source.len(), |n| i + n);
        if end - i >= 3 && !source[i].is_ascii_digit() {
            out.push(ident_hash(&source[i..end]));
        }
        i = end;
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Parsers and compiled queries, built once per scan rather than per file.
#[derive(Default)]
pub struct SymbolExtractor {
    cache: HashMap<&'static str, Option<(Parser, Query)>>,
}

impl SymbolExtractor {
    fn entry(&mut self, lang: &'static str) -> Option<&mut (Parser, Query)> {
        self.cache
            .entry(lang)
            .or_insert_with(|| {
                let query_lang = if lang == "tsx" { "typescript" } else { lang };
                let src = QUERIES.iter().find(|(l, _)| *l == query_lang)?.1;
                let language = grammar(lang)?;
                let mut parser = Parser::new();
                parser.set_language(&language).ok()?;
                let query = Query::new(&language, src).ok()?;
                Some((parser, query))
            })
            .as_mut()
    }

    /// Function/class/protocol definitions, grouped by capture name in the order
    /// a name first appears, each group in document order — as Python's
    /// `QueryCursor.captures()` dict comes out.
    pub fn extract(&mut self, path: &Path, lang: &'static str) -> Vec<Symbol> {
        std::fs::read(path).map_or_else(|_| Vec::new(), |source| self.extract_source(&source, lang))
    }

    /// `extract` on bytes already read: a scan reads each file once.
    pub fn extract_source(&mut self, source: &[u8], lang: &'static str) -> Vec<Symbol> {
        let Some((parser, query)) = self.entry(lang) else {
            return Vec::new();
        };
        let Some(tree) = parser.parse(source, None) else {
            return Vec::new();
        };
        let names = query.capture_names();
        let mut groups: Vec<(u32, Vec<(usize, Symbol)>)> = Vec::new();
        // The node each name belongs to: nesting is read off these ranges.
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let mut cursor = QueryCursor::new();
        let mut caps = cursor.captures(query, tree.root_node(), source);
        while let Some((m, idx)) = caps.next() {
            let cap = m.captures[*idx];
            let cname = names[cap.index as usize];
            let kind = if cname.contains("protocol") {
                "protocol"
            } else if cname.contains("func") {
                "function"
            } else {
                "class"
            };
            let mut name = String::from_utf8_lossy(&source[cap.node.byte_range()]).into_owned();
            let quoted = name.len() > 1
                && name.starts_with(['"', '\''])
                && name.ends_with(name.chars().next().unwrap_or(' '));
            if lang == "hcl" && quoted {
                name = name[1..name.len() - 1].to_string();
            }
            let sym = Symbol {
                name,
                kind,
                line: cap.node.start_position().row as i64 + 1,
                depth: 0,
                sig: signature(source, cap.node.start_byte()),
            };
            let def = cap.node.parent().unwrap_or(cap.node);
            ranges.push((def.start_byte(), def.end_byte()));
            let at = ranges.len() - 1;
            match groups.iter_mut().find(|(i, _)| *i == cap.index) {
                Some((_, g)) => g.push((at, sym)),
                None => groups.push((cap.index, vec![(at, sym)])),
            }
        }
        let depths = depths(&ranges);
        groups
            .into_iter()
            .flat_map(|(_, g)| g)
            .map(|(at, mut s)| {
                s.depth = depths[at];
                s
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symbols_come_grouped_by_capture_in_first_appearance_order() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("order.py");
        std::fs::write(&p, "class First:\n    def method(self):\n        pass\n\ndef top():\n    pass\n\nclass Second:\n    pass\n").unwrap();
        let got: Vec<(String, &str, i64)> = SymbolExtractor::default()
            .extract(&p, "python")
            .into_iter()
            .map(|s| (s.name, s.kind, s.line))
            .collect();
        let want = [
            ("First", "class", 1),
            ("Second", "class", 8),
            ("method", "function", 2),
            ("top", "function", 5),
        ];
        assert_eq!(got, want.map(|(n, k, l)| (n.to_string(), k, l)));
    }

    #[test]
    fn a_definition_knows_its_depth_and_its_line() {
        let src = b"class First:\n    def method(self, x):\n        def inner():\n            pass\n\nasync def top(a, b):\n    pass\n";
        let got: Vec<(String, i64, String)> = SymbolExtractor::default()
            .extract_source(src, "python")
            .into_iter()
            .map(|s| (s.name, s.depth, s.sig))
            .collect();
        let want = [
            ("First", 0, "class First:"),
            ("method", 1, "def method(self, x):"),
            ("inner", 2, "def inner():"),
            ("top", 0, "async def top(a, b):"),
        ];
        assert_eq!(got, want.map(|(n, d, s)| (n.to_string(), d, s.to_string())));
        // A Rust method sits in an impl block, which is not a definition: top-level.
        let rs = b"struct A;\nimpl A {\n    pub fn go(&self) -> u8 {\n        fn helper() {}\n        1\n    }\n}\n";
        let got: Vec<(String, i64, String)> = SymbolExtractor::default()
            .extract_source(rs, "rust")
            .into_iter()
            .map(|s| (s.name, s.depth, s.sig))
            .collect();
        assert!(
            got.contains(&("go".into(), 0, "pub fn go(&self) -> u8".into())),
            "{got:?}"
        );
        assert!(
            got.contains(&("helper".into(), 1, "fn helper() {}".into())),
            "{got:?}"
        );
    }

    #[test]
    fn identifiers_are_hashed_once_each_and_short_ones_left_out() {
        let h = ident_hashes(b"render_frame(x, fn_2) + render_frame.go; 42abc Ok");
        let mut want = vec![ident_hash(b"render_frame"), ident_hash(b"fn_2")];
        want.sort_unstable();
        assert_eq!(h, want);
        assert!(ident_hashes(&vec![b'a'; IDENT_MAX_BYTES + 1]).is_empty());
    }

    #[test]
    fn every_grammar_compiles_its_query() {
        let mut ex = SymbolExtractor::default();
        for (lang, _) in QUERIES {
            assert!(ex.entry(lang).is_some(), "{lang}");
        }
    }

    #[test]
    fn suffix_is_pythons() {
        assert_eq!(suffix("a.min.js"), ".js");
        assert_eq!(suffix(".bashrc"), "");
        assert_eq!(suffix("Makefile"), "");
    }
}

#[cfg(test)]
mod skip_tests {
    #[test]
    fn a_project_under_a_build_folder_is_still_indexed() {
        let t = tempfile::tempdir().unwrap();
        let root = t.path().join("build").join("proj");
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::create_dir_all(root.join("node_modules/x")).unwrap();
        std::fs::write(root.join("src/a.py"), "def a():\n    pass\n").unwrap();
        std::fs::write(root.join("node_modules/x/b.js"), "function b() {}\n").unwrap();
        let files: Vec<String> = super::project_files(&root)
            .into_iter()
            .map(|(p, _)| {
                p.strip_prefix(&root)
                    .unwrap()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        assert_eq!(files, ["src/a.py"]);
    }
}
