//! `solograph scan` against real git repositories, for three things the review of
//! 28 Oct 2026 reproduced: a hook's GIT_DIR read another worktree's index, a
//! conflicted path failed the scan, and `scan` rewrote a registry it was only
//! meant to read (re-adding repos a client profile had excluded).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn git(dir: &Path, args: &[&str]) {
    let ok = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(["-c", "user.email=t@example.com", "-c", "user.name=t"])
        .args(args)
        .env_remove("GIT_DIR")
        .env_remove("GIT_INDEX_FILE")
        .output()
        .unwrap();
    // A merge that conflicts exits 1 on purpose.
    assert!(
        ok.status.success() || args[0] == "merge",
        "git {args:?}: {}",
        String::from_utf8_lossy(&ok.stderr)
    );
}

fn repo(dir: &Path, file: &str, code: &str) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    git(dir, &["init", "-q", "-b", "main"]);
    std::fs::write(dir.join(file), code).unwrap();
    git(dir, &["add", "-A"]);
    git(dir, &["commit", "-qm", "init"]);
    dir.to_path_buf()
}

fn solograph(t: &Path, args: &[&str], env: &[(&str, &Path)]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_solograph"));
    cmd.args(args)
        .env("HOME", t)
        .env("CODEGRAPH_REGISTRY", t.join("registry.yaml"))
        .env("SOLOGRAPH_PORTFOLIO_DB", t.join("portfolio.db"))
        .env("SOLOGRAPH_LOG", "off")
        .env_remove("CODEGRAPH_SCAN_PATH");
    for (k, v) in env {
        cmd.env(k, v);
    }
    cmd.output().unwrap()
}

fn registry(t: &Path, projects: &[(&str, &Path)]) {
    let mut y = String::from("projects:\n");
    for (name, path) in projects {
        y += &format!("- name: \"{name}\"\n  path: \"{}\"\n", path.display());
    }
    std::fs::write(t.join("registry.yaml"), y).unwrap();
}

fn symbols(t: &Path, q: &str) -> String {
    String::from_utf8_lossy(&solograph(t, &["symbols", q], &[]).stdout).into_owned()
}

#[test]
fn a_hooks_git_dir_does_not_redirect_the_scan() {
    let t = tempfile::tempdir().unwrap();
    let main = repo(
        &t.path().join("main"),
        "a.py",
        "def main_only_function():\n    pass\n",
    );
    let other = repo(
        &t.path().join("other"),
        "b.py",
        "def other_function():\n    pass\n",
    );
    registry(t.path(), &[("main", &main)]);
    let out = solograph(
        t.path(),
        &["scan", "-p", "main"],
        &[
            ("GIT_DIR", &other.join(".git")),
            ("GIT_INDEX_FILE", &other.join(".git/index")),
        ],
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(symbols(t.path(), "main only function").contains("main_only_function"));
}

#[test]
fn a_conflicted_path_mid_merge_does_not_fail_the_scan() {
    let t = tempfile::tempdir().unwrap();
    let r = repo(
        &t.path().join("r"),
        "a.py",
        "def shared_function():\n    return 0\n",
    );
    git(&r, &["checkout", "-qb", "side"]);
    std::fs::write(r.join("a.py"), "def shared_function():\n    return 1\n").unwrap();
    git(&r, &["commit", "-qam", "side"]);
    git(&r, &["checkout", "-q", "main"]);
    std::fs::write(r.join("a.py"), "def shared_function():\n    return 2\n").unwrap();
    git(&r, &["commit", "-qam", "main"]);
    git(&r, &["merge", "-q", "side"]);
    registry(t.path(), &[("r", &r)]);
    let out = solograph(t.path(), &["scan", "-p", "r"], &[]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn scan_reads_the_registry_and_never_rewrites_it() {
    let t = tempfile::tempdir().unwrap();
    let projects = t.path().join("projects");
    let kept = repo(
        &projects.join("kept"),
        "a.py",
        "def kept_function():\n    pass\n",
    );
    repo(
        &projects.join("excluded"),
        "b.py",
        "def excluded_function():\n    pass\n",
    );
    registry(t.path(), &[("kept", &kept)]);
    let before = std::fs::read_to_string(t.path().join("registry.yaml")).unwrap();
    let out = solograph(t.path(), &["scan"], &[("CODEGRAPH_SCAN_PATH", &projects)]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        std::fs::read_to_string(t.path().join("registry.yaml")).unwrap(),
        before
    );
    assert!(!symbols(t.path(), "excluded function").contains("excluded_function"));
}

#[test]
fn without_a_registry_scan_builds_one_only_from_named_folders() {
    let t = tempfile::tempdir().unwrap();
    let out = solograph(t.path(), &["scan"], &[]);
    assert!(!out.status.success());
    assert!(!t.path().join("registry.yaml").exists());

    let projects = t.path().join("projects");
    repo(
        &projects.join("app"),
        "a.py",
        "def app_function():\n    pass\n",
    );
    let out = solograph(t.path(), &["scan"], &[("CODEGRAPH_SCAN_PATH", &projects)]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(symbols(t.path(), "app function").contains("app_function"));
}

fn indexed(t: &Path) -> PathBuf {
    let a = repo(&t.join("app"), "a.py", "def original(): pass\n");
    registry(t, &[("app", &a)]);
    assert!(solograph(t, &["scan"], &[]).status.success());
    a
}
#[test]
fn corrupt_index_keeps_symbols() {
    let tmp = tempfile::tempdir().unwrap();
    let t = tmp.path();
    let a = indexed(t);
    std::fs::write(a.join(".gitignore"), "ignore.py").unwrap();
    std::fs::write(a.join("ignore.py"), "def ignored(): pass").unwrap();
    std::fs::write(a.join(".git/index"), "broken").unwrap();
    assert!(!solograph(t, &["scan"], &[]).status.success());
    assert!(symbols(t, "original").contains("original"));
    assert!(!symbols(t, "ignored").contains("ignored"));
}
#[test]
fn registry_mismatch() {
    let tmp = tempfile::tempdir().unwrap();
    let t = tmp.path();
    indexed(t);
    let b = t.join("b.yaml");
    std::fs::write(&b, "projects: []").unwrap();
    assert!(
        !solograph(t, &["scan", "-r", b.to_str().unwrap()], &[])
            .status
            .success()
    );
    assert!(symbols(t, "original").contains("original"));
    assert!(
        !solograph(
            t,
            &[
                "scan",
                "-r",
                b.to_str().unwrap(),
                "-p",
                "absent",
                "--replace-registry"
            ],
            &[]
        )
        .status
        .success()
    );
    assert!(symbols(t, "original").contains("original"));
    assert!(
        solograph(
            t,
            &["scan", "-r", b.to_str().unwrap(), "--replace-registry"],
            &[]
        )
        .status
        .success()
    );
    assert!(!symbols(t, "original").contains("original"));
}
#[test]
fn unreadable_retries() {
    use std::os::unix::fs::PermissionsExt;
    let tmp = tempfile::tempdir().unwrap();
    let t = tmp.path();
    let file = indexed(t).join("a.py");
    std::fs::write(&file, "def replacement(): pass\n").unwrap();
    std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o000)).unwrap();
    let out = solograph(t, &["scan"], &[]);
    std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o644)).unwrap();
    assert!(symbols(t, "original").contains("original"));
    assert!(String::from_utf8_lossy(&out.stdout).contains("app: unchanged, 1 unreadable"));
    assert!(solograph(t, &["scan"], &[]).status.success());
    assert!(symbols(t, "replacement").contains("replacement"));
}
#[test]
fn excluded_and_foreign() {
    let tmp = tempfile::tempdir().unwrap();
    let t = tmp.path();
    let a = indexed(t);
    let b = repo(&t.join("other"), "b.py", "def another(): pass");
    for status in ["foreign", "excluded"] {
        std::fs::write(t.join("registry.yaml"),format!("projects:\n- name: app\n  path: {}\n  status: {status}\n- name: other\n  path: {}\n",a.display(),b.display())).unwrap();
        assert!(
            solograph(t, &["registry"], &[("CODEGRAPH_SCAN_PATH", t)])
                .status
                .success()
        );
        assert!(solograph(t, &["scan"], &[]).status.success());
        assert!(!symbols(t, "original").contains("original"));
        let named = solograph(t, &["scan", "-p", "app"], &[]);
        assert_eq!(named.status.success(), status == "foreign");
        assert!(solograph(t, &["scan", "-p", "other"], &[]).status.success());
        assert_eq!(
            symbols(t, "original").contains("original"),
            status == "foreign"
        );
    }
}

#[test]
fn missing_index_survives() {
    let tmp = tempfile::tempdir().unwrap();
    let t = tmp.path();
    let a = indexed(t);
    std::fs::rename(&a, t.join(".away")).unwrap();
    assert!(
        solograph(t, &["registry"], &[("CODEGRAPH_SCAN_PATH", t)])
            .status
            .success()
    );
    assert!(solograph(t, &["scan"], &[]).status.success());
    assert!(symbols(t, "original").contains("original"));
}

#[test]
fn a_folder_inside_a_checkout_keeps_its_ignore_rules() {
    let tmp = tempfile::tempdir().unwrap();
    let t = tmp.path();
    let mono = t.join("mono");
    let sub = mono.join("apps/web");
    std::fs::create_dir_all(&sub).unwrap();
    std::fs::write(sub.join("a.py"), "def tracked_one(): pass\n").unwrap();
    std::fs::write(sub.join("b.py"), "def left_out(): pass\n").unwrap();
    for args in [&["init", "-q"][..], &["add", "apps/web/a.py"][..]] {
        let git = Command::new("git").current_dir(&mono).args(args).status();
        assert!(git.unwrap().success());
    }
    registry(t, &[("web", &sub)]);
    assert!(solograph(t, &["scan"], &[]).status.success());
    assert!(symbols(t, "tracked one").contains("tracked_one"));
    assert!(!symbols(t, "left out").contains("left_out"));
}
