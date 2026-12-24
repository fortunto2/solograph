//! Port of tests/test_portfolio.py.

use std::path::Path;

use serde_json::{Value, json};

use super::Portfolio;
use crate::registry::Project;
use crate::scanner::SymbolExtractor;

const VIDEO: [(&str, &str); 3] = [
    (
        "src/montage.py",
        "class MontageProfile:\n    pass\n\n\ndef resolve_montage_profile(name):\n    return name\n",
    ),
    ("src/render.py", "def render_frame(x):\n    return x\n"),
    (
        "pyproject.toml",
        "[project]\nname = \"video\"\ndependencies = [\"requests>=2\", \"numpy\"]\n",
    ),
];

fn project(tmp: &Path, name: &str, files: &[(&str, &str)]) -> Project {
    let root = tmp.join(name);
    std::fs::create_dir_all(&root).unwrap();
    for (rel, text) in files {
        let p = root.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    }
    Project {
        name: name.into(),
        path: root.display().to_string(),
        status: "active".into(),
        stacks: vec!["python".into()],
        ..Default::default()
    }
}

fn scanned(tmp: &Path, projects: &[Project]) -> Portfolio {
    let mut pf = Portfolio::open(Some(&tmp.join("portfolio.db"))).unwrap();
    pf.sync_projects(projects, None, false).unwrap();
    for p in projects {
        pf.scan_project(&p.name, Path::new(&p.path), &mut SymbolExtractor::default())
            .unwrap();
    }
    pf
}

fn names(hits: &[Value]) -> Vec<String> {
    hits.iter()
        .map(|h| h["name"].as_str().unwrap().to_string())
        .collect()
}

#[test]
fn a_query_by_words_finds_both_spellings() {
    let t = tempfile::tempdir().unwrap();
    let pf = scanned(t.path(), &[project(t.path(), "video", &VIDEO)]);
    let hits = pf
        .search_symbols("montage profile", 20, None, None)
        .unwrap();
    let mut top: Vec<String> = names(&hits).into_iter().take(2).collect();
    top.sort();
    assert_eq!(top, ["MontageProfile", "resolve_montage_profile"]);
    let hit = hits
        .iter()
        .find(|h| h["name"] == "resolve_montage_profile")
        .unwrap();
    assert_eq!(
        (&hit["project"], &hit["file"], &hit["line"], &hit["kind"]),
        (
            &json!("video"),
            &json!("src/montage.py"),
            &json!(5),
            &json!("function")
        )
    );
}

#[test]
fn an_exact_name_comes_first() {
    let t = tempfile::tempdir().unwrap();
    let pf = scanned(t.path(), &[project(t.path(), "video", &VIDEO)]);
    assert_eq!(
        pf.search_symbols("MontageProfile", 20, None, None).unwrap()[0]["name"],
        "MontageProfile"
    );
    assert_eq!(
        pf.search_symbols("resolve_montage_profile", 20, None, None)
            .unwrap()[0]["name"],
        "resolve_montage_profile"
    );
}

#[test]
fn project_and_kind_filters() {
    let t = tempfile::tempdir().unwrap();
    let pf = scanned(
        t.path(),
        &[
            project(t.path(), "a", &VIDEO),
            project(
                t.path(),
                "b",
                &[("x.py", "def montage_profile():\n    pass\n")],
            ),
        ],
    );
    assert!(
        pf.search_symbols("montage profile", 20, Some("b"), None)
            .unwrap()
            .iter()
            .all(|h| h["project"] == "b")
    );
    assert!(
        pf.search_symbols("montage profile", 20, None, Some("class"))
            .unwrap()
            .iter()
            .all(|h| h["kind"] == "class")
    );
}

#[test]
fn a_second_scan_reads_nothing_and_an_edit_reads_one_file() {
    let t = tempfile::tempdir().unwrap();
    let p = project(t.path(), "video", &VIDEO);
    let mut pf = Portfolio::open(Some(&t.path().join("portfolio.db"))).unwrap();
    pf.sync_projects(std::slice::from_ref(&p), None, false)
        .unwrap();
    let mut ex = SymbolExtractor::default();
    assert_eq!(
        pf.scan_project("video", Path::new(&p.path), &mut ex)
            .unwrap()
            .read,
        3
    );
    assert_eq!(
        pf.scan_project("video", Path::new(&p.path), &mut ex)
            .unwrap()
            .read,
        0
    );
    std::fs::write(
        t.path().join("video/src/render.py"),
        "def render_thumbnail(x):\n    return x\n",
    )
    .unwrap();
    assert_eq!(
        pf.scan_project("video", Path::new(&p.path), &mut ex)
            .unwrap()
            .read,
        1
    );
    assert!(
        !names(&pf.search_symbols("render frame", 20, None, None).unwrap())
            .contains(&"render_frame".to_string())
    );
    assert_eq!(
        pf.search_symbols("render thumbnail", 20, None, None)
            .unwrap()[0]["name"],
        "render_thumbnail"
    );
}

#[test]
fn a_deleted_file_takes_its_symbols_with_it() {
    let t = tempfile::tempdir().unwrap();
    let p = project(t.path(), "video", &VIDEO);
    let mut pf = scanned(t.path(), std::slice::from_ref(&p));
    std::fs::remove_file(t.path().join("video/src/render.py")).unwrap();
    assert_eq!(
        pf.scan_project("video", Path::new(&p.path), &mut SymbolExtractor::default())
            .unwrap()
            .removed,
        1
    );
    assert!(
        pf.search_symbols("render", 20, None, None)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn packages_and_who_shares_them() {
    let t = tempfile::tempdir().unwrap();
    let b = project(
        t.path(),
        "b",
        &[(
            "pyproject.toml",
            "[project]\nname = \"b\"\ndependencies = [\"requests\"]\n",
        )],
    );
    let pf = scanned(t.path(), &[project(t.path(), "a", &VIDEO), b]);
    assert_eq!(
        pf.shared_packages(None).unwrap(),
        [json!({"package": "requests", "source": "pip", "projects": ["a", "b"]})]
    );
    assert_eq!(
        pf.shared_packages(Some("numpy")).unwrap(),
        [json!({"package": "numpy", "source": "pip", "projects": ["a"]})]
    );
}

#[test]
fn a_project_dropped_from_the_registry_leaves_the_store() {
    let t = tempfile::tempdir().unwrap();
    let a = project(t.path(), "a", &VIDEO);
    let mut pf = scanned(
        t.path(),
        &[
            a.clone(),
            project(t.path(), "b", &[("x.py", "def only_in_b():\n    pass\n")]),
        ],
    );
    pf.sync_projects(&[a], None, false).unwrap();
    assert!(
        pf.search_symbols("only in b", 20, None, None)
            .unwrap()
            .is_empty()
    );
    assert_eq!(pf.stats().unwrap()["projects"], 1);
}

#[test]
fn a_name_with_a_quote_is_just_a_name() {
    let t = tempfile::tempdir().unwrap();
    let pf = scanned(t.path(), &[project(t.path(), "Rustam's app", &VIDEO)]);
    assert_eq!(
        pf.explain("Rustam's app").unwrap().unwrap()["counts"]["files"],
        3
    );
    assert!(
        !pf.search_symbols("montage", 20, Some("Rustam's app"), None)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn explain_says_what_a_project_is_made_of() {
    let t = tempfile::tempdir().unwrap();
    let pf = scanned(t.path(), &[project(t.path(), "video", &VIDEO)]);
    let data = pf.explain("video").unwrap().unwrap();
    assert_eq!(data["stack"], "python");
    assert_eq!(
        data["counts"],
        json!({"files": 3, "symbols": 3, "packages": 2})
    );
    assert_eq!(data["languages"][0][0], "python");
    assert!(
        data["dependencies"]
            .as_array()
            .unwrap()
            .contains(&json!(["requests", "pip"]))
    );
    assert_eq!(
        pf.explain("nope").unwrap().unwrap_err(),
        "Project 'nope' not found."
    );
    assert_eq!(pf.resolve("VIDEO").unwrap().as_deref(), Some("video"));
}

#[test]
fn all_words_rank_above_some_words() {
    let t = tempfile::tempdir().unwrap();
    let pf = scanned(
        t.path(),
        &[project(
            t.path(),
            "video",
            &[(
                "a.py",
                "def render_frame():\n    pass\n\n\ndef render_page():\n    pass\n",
            )],
        )],
    );
    assert_eq!(
        names(&pf.search_symbols("render frame", 20, None, None).unwrap()),
        ["render_frame", "render_page"]
    );
}

fn refs(pf: &Portfolio, name: &str) -> Option<i64> {
    pf.db
        .query_row("SELECT refs FROM symbols WHERE name = ?", [name], |r| {
            r.get(0)
        })
        .unwrap()
}

#[test]
fn references_are_counted_per_project_and_follow_an_edit_of_another_file() {
    let t = tempfile::tempdir().unwrap();
    let files = [
        ("src/render.py", "def render_frame(x):\n    return x\n"),
        (
            "src/a.py",
            "from render import render_frame\nrender_frame(1)\n",
        ),
        ("src/b.py", "import render\nrender.render_frame(2)\n"),
        ("notes.yml", "render_frame: mentioned in config, not code\n"),
    ];
    let p = project(t.path(), "video", &files);
    let other = project(t.path(), "other", &[("x.py", "render_frame = 1\n")]);
    let mut pf = scanned(t.path(), &[p.clone(), other]);
    assert_eq!(
        refs(&pf, "render_frame"),
        Some(2),
        "two other code files of the same project; not the defining file, the yaml or another project"
    );
    // b.py stops mentioning it: render.py is not read again, its count still moves.
    std::fs::write(t.path().join("video/src/b.py"), "import render\n").unwrap();
    let r = pf
        .scan_project("video", Path::new(&p.path), &mut SymbolExtractor::default())
        .unwrap();
    assert_eq!((r.read, refs(&pf, "render_frame")), (1, Some(1)));
}

#[test]
fn the_map_puts_the_matching_file_first_with_its_signatures() {
    let t = tempfile::tempdir().unwrap();
    let pf = scanned(t.path(), &[project(t.path(), "video", &VIDEO)]);
    let map = pf
        .repo_map("where is the montage profile", Some("VIDEO"), 3000)
        .unwrap();
    assert_eq!(
        map.replace(
            &format!(", scanned_at {}", pf.scanned_at("video").unwrap().unwrap()),
            ""
        ),
        "# map of video: 2 of 3 files, 1 match \"where is the montage profile\", best first; each line is `line: signature`\n\
         src/montage.py\n  1: class MontageProfile:\n  5: def resolve_montage_profile(name):\n\
         # no query match below: the most referred-to files\n\
         src/render.py\n  1: def render_frame(x):\n"
    );
    assert!(
        pf.repo_map("", None, 3000)
            .unwrap()
            .contains("video: src/render.py\n")
    );
    assert_eq!(
        pf.repo_map("x", Some("nope"), 3000)
            .unwrap_err()
            .to_string(),
        "Project 'nope' not found."
    );
}

#[test]
fn a_store_from_before_maps_gains_its_columns_and_is_read_again() {
    let t = tempfile::tempdir().unwrap();
    let p = project(t.path(), "video", &VIDEO);
    let db = t.path().join("portfolio.db");
    {
        let pf = scanned(t.path(), std::slice::from_ref(&p));
        // The store as 0.23 left it: no map columns, version 0.
        pf.db
            .execute_batch(
                "ALTER TABLE files DROP COLUMN idents; ALTER TABLE symbols DROP COLUMN depth; \
                 ALTER TABLE symbols DROP COLUMN sig; ALTER TABLE symbols DROP COLUMN refs; \
                 PRAGMA user_version = 0;",
            )
            .unwrap();
    }
    let mut pf = Portfolio::open(Some(&db)).unwrap();
    assert!(
        pf.repo_map("montage", Some("video"), 3000)
            .unwrap()
            .contains("  1: class MontageProfile\n"),
        "before the next scan a map still answers, with `kind name` for a signature"
    );
    let r = pf
        .scan_project("video", Path::new(&p.path), &mut SymbolExtractor::default())
        .unwrap();
    assert_eq!((r.read, r.unchanged), (3, 0));
    assert!(
        pf.repo_map("montage", Some("video"), 3000)
            .unwrap()
            .contains("  1: class MontageProfile:\n")
    );
    drop(pf);
    let mut pf = Portfolio::open(Some(&db)).unwrap();
    let r = pf
        .scan_project("video", Path::new(&p.path), &mut SymbolExtractor::default())
        .unwrap();
    assert_eq!(r.read, 0, "migrated once, not on every open");
}

#[test]
fn symbol_scope_and_freshness() {
    let t = tempfile::tempdir().unwrap();
    let a = project(t.path(), "video", &VIDEO);
    let mut pf = scanned(t.path(), std::slice::from_ref(&a));
    let hits = pf
        .search_symbols("render_frame", 20, Some("VIDEO"), None)
        .unwrap();
    assert!(hits[0]["scanned_at"].is_string());
    assert!(
        pf.repo_map("render", Some("VIDEO"), 500)
            .unwrap()
            .contains("scanned_at")
    );
    assert!(pf.explain("video").unwrap().unwrap()["scanned_at"].is_string());
    assert!(
        pf.search_symbols("render", 20, Some("absent"), None)
            .is_err()
    );
    assert!(
        pf.search_symbols("render", 20, None, Some("bogus"))
            .is_err()
    );
    assert!(!pf.dependencies("VIDEO").unwrap().is_empty());
    assert!(pf.dependencies("absent").is_err());
    let dupes = |project| {
        pf.dupes(&super::queries::DupesQuery {
            matching: None,
            project: Some(project),
            min: 1,
            limit: 20,
        })
    };
    assert!(!dupes("VIDEO").unwrap().is_empty());
    assert!(dupes("absent").is_err());
    pf.sync_projects(&[a, project(t.path(), "new", &[])], None, false)
        .unwrap();
    assert!(
        pf.search_symbols("render", 20, Some("new"), None)
            .unwrap_err()
            .to_string()
            .contains("not indexed")
    );
}

#[test]
fn exact_before_cut() {
    let t = tempfile::tempdir().unwrap();
    let src = "def configure(): pass\n".repeat(150) + "def config(): pass\n";
    let pf = scanned(t.path(), &[project(t.path(), "video", &[("a.py", &src)])]);
    assert_eq!(
        pf.search_symbols("config", 20, None, None).unwrap()[0]["name"],
        "config"
    );
}

#[test]
fn typescript_and_v1_upgrade() {
    let t = tempfile::tempdir().unwrap();
    let src = "interface Shape {}\ntype Alias = Shape;\nenum Color { Red }\nabstract class Base {}";
    let a = project(t.path(), "video", &[("a.ts", src), ("b.tsx", src)]);
    let pf = scanned(t.path(), std::slice::from_ref(&a));
    pf.db.execute_batch("PRAGMA user_version=1").unwrap();
    drop(pf);
    let mut pf = Portfolio::open(Some(&t.path().join("portfolio.db"))).unwrap();
    let r = pf
        .scan_project("video", Path::new(&a.path), &mut SymbolExtractor::default())
        .unwrap();
    assert_eq!(r.read, 2);
    for name in ["Shape", "Alias", "Color", "Base"] {
        assert_eq!(
            pf.search_symbols(name, 20, None, None).unwrap().len(),
            2,
            "{name}"
        );
    }
}

#[test]
fn nested_manifests() {
    let t = tempfile::tempdir().unwrap();
    let a = project(
        t.path(),
        "video",
        &[
            ("a/b/package.json", r#"{"dependencies":{"react":"1"}}"#),
            (
                "a/b/project.yml",
                "packages:\n  Stars:\n    url: https://example.org/Stars.git\n",
            ),
            (
                "a/b/Package.swift",
                r#".package(path: "../Local"), .package(name: "Named", url: "https://example.org/Repo.git", from: "1")"#,
            ),
            (
                "a/b/pyproject.toml",
                "[project.optional-dependencies]\nx=['extra']\n[dependency-groups]\ndev=['pytest',{include-group='base'}]",
            ),
            (
                "a/b/Cargo.toml",
                "[target.'cfg(unix)'.dependencies]\nlibc='1'",
            ),
        ],
    );
    for args in [["init", "-q"], ["add", "a"]] {
        assert!(
            std::process::Command::new("git")
                .current_dir(&a.path)
                .args(args)
                .status()
                .unwrap()
                .success()
        );
    }
    std::fs::write(
        Path::new(&a.path).join("package.json"),
        r#"{"dependencies":{"untracked":"1"}}"#,
    )
    .unwrap();
    let pf = scanned(t.path(), &[a]);
    for absent in ["untracked", "base"] {
        assert!(pf.shared_packages(Some(absent)).unwrap().is_empty());
    }
    for name in [
        "react", "Stars", "Local", "Named", "extra", "pytest", "libc",
    ] {
        assert!(
            !pf.shared_packages(Some(name)).unwrap().is_empty(),
            "{name}"
        );
    }
}
