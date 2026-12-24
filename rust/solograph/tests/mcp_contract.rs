//! The binary as a client sees it: spawned, spoken to over stdio, every tool
//! called. A list arrives as one JSON block per item plus
//! structuredContent.result, a dict as one JSON block; the connect answer carries
//! the instructions an agent with tool search reads before any tool.

use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use serde_json::{Value, json};

struct Client {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    id: u64,
}

impl Client {
    fn start(env: &[(&str, String)]) -> Self {
        let mut c = Self::spawn(env);
        let init = c.rpc("initialize", json!({"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}));
        assert_eq!(init["result"]["serverInfo"]["name"], "solograph");
        let instructions = init["result"]["instructions"].as_str().unwrap();
        assert!(instructions.contains("session_search") && instructions.len() < 4096);
        writeln!(
            c.stdin,
            r#"{{"jsonrpc":"2.0","method":"notifications/initialized"}}"#
        )
        .unwrap();
        c
    }

    /// A client on the stateless protocol (2026-07-28): no initialize, every request
    /// carries its version and capabilities in `_meta`.
    fn spawn(env: &[(&str, String)]) -> Self {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_solograph"));
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        for (k, v) in env {
            cmd.env(k, v);
        }
        let mut child = cmd.spawn().expect("binary starts");
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Self {
            child,
            stdin,
            stdout,
            id: 0,
        }
    }

    fn stateless(&mut self, method: &str, mut params: Value) -> Value {
        params["_meta"] = json!({
            "io.modelcontextprotocol/protocolVersion": "2026-07-28",
            "io.modelcontextprotocol/clientCapabilities": {"extensions": {"io.modelcontextprotocol/skills": {}}},
            "io.modelcontextprotocol/clientInfo": {"name": "t", "version": "1"},
        });
        self.rpc(method, params)
    }

    fn rpc(&mut self, method: &str, params: Value) -> Value {
        self.id += 1;
        let msg = json!({"jsonrpc": "2.0", "id": self.id, "method": method, "params": params});
        writeln!(self.stdin, "{msg}").unwrap();
        loop {
            let mut line = String::new();
            assert!(
                self.stdout.read_line(&mut line).unwrap() > 0,
                "server closed stdout"
            );
            let v: Value = serde_json::from_str(&line).unwrap();
            if v["id"] == json!(self.id) {
                return v;
            }
        }
    }

    fn call(&mut self, name: &str, args: Value) -> Value {
        let r = self.rpc("tools/call", json!({"name": name, "arguments": args}));
        assert!(r["result"]["isError"] != true, "{name}: {r}");
        r["result"].clone()
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.child.kill();
    }
}

fn list(result: &Value) -> Vec<Value> {
    let items = result["structuredContent"]["result"]
        .as_array()
        .cloned()
        .expect("a list result");
    assert_eq!(
        result["content"].as_array().unwrap().len(),
        items.len(),
        "one text block per item"
    );
    items
}

fn dict(result: &Value) -> Value {
    assert!(result.get("structuredContent").is_none_or(Value::is_null));
    serde_json::from_str(result["content"][0]["text"].as_str().unwrap()).unwrap()
}

fn fixture(t: &Path) -> Vec<(&'static str, String)> {
    let proj = t.join("claude/projects/-w-app");
    std::fs::create_dir_all(&proj).unwrap();
    let line = json!({"type": "user", "cwd": "/w/app", "timestamp": "2026-10-01T10:00:00Z", "message": {"content": "graph rebuild please"}});
    std::fs::write(proj.join("s1.jsonl"), format!("{line}\n")).unwrap();
    std::fs::create_dir_all(t.join("kb/wiki")).unwrap();
    std::fs::write(
        t.join("kb/wiki/note.md"),
        "---\ntitle: Graph notes\ntype: concept\n---\ntree-sitter",
    )
    .unwrap();
    let repo = t.join("active/video");
    assert!(
        Command::new("git")
            .args(["init", "-q"])
            .arg(&repo)
            .env("HOME", t)
            .status()
            .unwrap()
            .success()
    );
    std::fs::write(
        repo.join("montage.py"),
        "class MontageProfile:\n    pass\n\ndef resolve_montage_profile():\n    pass\n",
    )
    .unwrap();
    assert!(
        Command::new("git")
            .current_dir(&repo)
            .args(["add", "montage.py"])
            .env("HOME", t)
            .status()
            .unwrap()
            .success()
    );
    let s = |p: &Path| p.display().to_string();
    vec![
        ("HOME", s(t)),
        ("CLAUDE_SESSIONS_DIR", s(&t.join("claude"))),
        ("CODEGRAPH_SESSIONS_DB", s(&t.join("db/sessions"))),
        ("KB_PATH", s(&t.join("kb"))),
        ("SOURCES_ROOT", s(&t.join("db/sources"))),
        ("SOLOGRAPH_PORTFOLIO_DB", s(&t.join("db/portfolio.db"))),
        ("CODEGRAPH_REGISTRY", s(&t.join("registry.yaml"))),
        ("CODEGRAPH_SCAN_PATH", s(&t.join("active"))),
    ]
}

#[test]
fn every_tool_answers() {
    let t = tempfile::tempdir().unwrap();
    let env = fixture(t.path());
    let scan = Command::new(env!("CARGO_BIN_EXE_solograph"))
        .arg("scan")
        .envs(env.iter().map(|(k, v)| (*k, v)))
        .output()
        .unwrap();
    assert!(
        scan.status.success(),
        "{}",
        String::from_utf8_lossy(&scan.stderr)
    );

    let mut c = Client::start(&env);
    let listed = c.rpc("tools/list", json!({}))["result"]["tools"].clone();
    for t in listed.as_array().unwrap() {
        // Every tool here reads: a client must see it say so, not fall back to the
        // spec default (destructive). The full rule is server::tests::every_served_tool_is_annotated.
        assert_eq!(t["annotations"]["readOnlyHint"], true, "{t}");
        assert_eq!(t["annotations"]["openWorldHint"], false, "{t}");
    }
    let mut got: Vec<&str> = listed
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    got.sort_unstable();
    assert_eq!(
        got,
        [
            "kb_search",
            "project_info",
            "session_search",
            "source_search",
            "symbol_search"
        ]
    );
    let upfront: Vec<&str> = listed
        .as_array()
        .unwrap()
        .iter()
        .filter(|t| t["_meta"]["anthropic/alwaysLoad"] == true)
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert_eq!(upfront.len(), 2, "{upfront:?}");

    let sessions = dict(&c.call("session_search", json!({"query": "graph"})));
    assert_eq!(sessions["results"][0]["session_id"], "s1");
    assert_eq!(sessions["coverage"]["status"], "complete");

    assert_eq!(
        list(&c.call("kb_search", json!({"query": "graph"})))[0]["file"],
        "wiki/note.md"
    );

    let symbols = list(&c.call("symbol_search", json!({"query": "montage profile"})));
    let names: Vec<&str> = symbols
        .iter()
        .map(|s| s["name"].as_str().unwrap())
        .collect();
    assert!(
        names.contains(&"MontageProfile") && names.contains(&"resolve_montage_profile"),
        "{names:?}"
    );

    // mode "map": plain text, not JSON: the file, then `line: signature`.
    let map = c.call(
        "symbol_search",
        json!({"query": "montage profile", "mode": "map", "project": "video", "budget": 500}),
    );
    assert!(map.get("structuredContent").is_none_or(Value::is_null));
    // The wording of a map is pinned in portfolio/tests.rs; here, that one arrives.
    let text = map["content"][0]["text"].as_str().unwrap();
    assert!(
        text.starts_with("# map of video: 1 of 1 files")
            && text.ends_with(
                "montage.py\n  1: class MontageProfile:\n  4: def resolve_montage_profile():\n"
            ),
        "{text}"
    );
    let bad = c.rpc(
        "tools/call",
        json!({"name": "symbol_search", "arguments": {"query": "x", "mode": "tree"}}),
    );
    assert_eq!(bad["result"]["isError"], true, "{bad}");
    let described = listed
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "symbol_search")
        .unwrap();
    assert!(
        described["description"]
            .as_str()
            .unwrap()
            .contains("mode \"map\"")
            && described["inputSchema"]["properties"]["mode"].is_object()
            && described["inputSchema"]["properties"]["budget"].is_object(),
        "the tool says when to ask for a map and how: {described}"
    );

    let all = dict(&c.call("project_info", json!({})));
    assert_eq!(all["projects"][0]["name"], "video");
    assert_eq!(all["counts"]["projects"], 1);
    assert_eq!(all["most_shared_packages"], json!([]));
    let video = dict(&c.call("project_info", json!({"name": "video"})));
    assert_eq!(
        (video["name"].clone(), video["counts"]["symbols"].clone()),
        (json!("video"), json!(2)),
        "the registry entry and what the index knows, in one answer"
    );
    assert_eq!(
        dict(&c.call("project_info", json!({"name": "VIDEO"})))["counts"]["symbols"],
        2,
        "any case finds the registry entry and, through its name, the index"
    );
    assert_eq!(
        dict(&c.call("project_info", json!({"name": "Rustam's app"})))["error"],
        "Project 'Rustam's app' not found."
    );
    assert!(list(&c.call("project_info", json!({"package": "nothing-like-it"}))).is_empty());

    assert!(list(&c.call("source_search", json!({"query": "pricing"}))).is_empty());
    let sources = dict(&c.call("source_search", json!({})));
    assert_eq!(
        (sources["sources"].clone(), sources["topics"].clone()),
        (json!([]), json!([]))
    );
    assert!(
        list(&c.call(
            "source_search",
            json!({"related": "https://youtu.be/abcdefghijk"})
        ))
        .is_empty()
    );
}

/// mail_search is listed only once a mail index exists, answers over stdio, and
/// is never offered by the read-only server other machines reach.
#[test]
fn mail_search_appears_with_the_index() {
    let t = tempfile::tempdir().unwrap();
    let mut env = fixture(t.path());
    let db = t.path().join("mail/mail.db");
    env.push(("SOLOMAIL_DB", db.display().to_string()));
    let tools = |c: &mut Client| -> Vec<String> {
        c.rpc("tools/list", json!({}))["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap().to_string())
            .collect()
    };
    let mut c = Client::start(&env);
    assert!(!tools(&mut c).contains(&"mail_search".to_string()));
    drop(c);

    // `mail status` opens (creates) the index; the accounts file may be empty.
    let accounts = t.path().join("accounts.toml");
    std::fs::write(&accounts, "[accounts]\n").unwrap();
    env.push(("SOLOMAIL_ACCOUNTS", accounts.display().to_string()));
    let st = Command::new(env!("CARGO_BIN_EXE_solograph"))
        .args(["mail", "status", "--json"])
        .envs(env.iter().map(|(k, v)| (*k, v)))
        .output()
        .unwrap();
    assert!(
        st.status.success(),
        "{}",
        String::from_utf8_lossy(&st.stderr)
    );
    assert!(db.exists());

    let mut c = Client::start(&env);
    let listed = tools(&mut c);
    for t in [
        "mail_search",
        "mail_people",
        "mail_graph",
        "mail_inbox",
        "mail_attachment",
    ] {
        assert!(listed.contains(&t.to_string()), "{t} in {listed:?}");
    }
    assert!(list(&c.call("mail_people", json!({"filter": "acme"}))).is_empty());
    let inbox = c.rpc(
        "tools/call",
        json!({"name": "mail_inbox", "arguments": {"days": "3"}}),
    );
    assert_ne!(inbox["result"]["isError"], true, "{inbox}");
    assert!(
        list(&c.call(
            "mail_search",
            json!({"query": "invoice from:acme newer_than:7d"})
        ))
        .is_empty()
    );
    let r = c.rpc(
        "tools/call",
        json!({"name": "mail_search", "arguments": {"thread_id": "nope"}}),
    );
    assert_eq!(r["result"]["isError"], true, "{r}");
}

/// people_search is listed only once the people graph exists, and finds a planted
/// person by a word in `about`, with identities grouped by kind.
#[test]
fn people_search_appears_with_the_graph() {
    let t = tempfile::tempdir().unwrap();
    let mut env = fixture(t.path());
    let db = t.path().join("people.db");
    env.push(("SOLOGRAPH_PEOPLE_DB", db.display().to_string()));
    let has = |c: &mut Client| {
        c.rpc("tools/list", json!({}))["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .any(|t| t["name"] == "people_search")
    };
    let mut c = Client::start(&env);
    assert!(!has(&mut c), "no graph, no tool");
    drop(c);

    let conn = rusqlite::Connection::open(&db).unwrap();
    conn.execute_batch(
        "CREATE TABLE person(pid INTEGER PRIMARY KEY, slug TEXT, name TEXT, names TEXT, sources TEXT,
            mail INTEGER, last INTEGER, tier TEXT, birthday TEXT, owe TEXT, about TEXT);
         CREATE TABLE identity(pid INTEGER, kind TEXT, value TEXT);
         INSERT INTO person VALUES (1, 'ann-lee', 'Ann Lee', '[]', '[\"linkedin\"]', 2, 1700000000,
            NULL, NULL, NULL, 'CISO @ Acme · Berlin');
         INSERT INTO identity VALUES (1, 'linkedin', 'https://www.linkedin.com/in/annlee');",
    )
    .unwrap();
    drop(conn);

    let mut c = Client::start(&env);
    assert!(has(&mut c));
    let hits = list(&c.call("people_search", json!({"query": "ciso", "n_results": "5"})));
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["slug"], "ann-lee");
    assert_eq!(hits[0]["last"], "2023-11-14");
    assert_eq!(
        hits[0]["identities"]["linkedin"][0],
        "https://www.linkedin.com/in/annlee"
    );
    assert!(list(&c.call("people_search", json!({"query": "paris"}))).is_empty());
    assert!(
        list(&c.call(
            "people_search",
            json!({"query": "ciso", "source": "telegram"})
        ))
        .is_empty()
    );
}

/// The skills extension (SEP-2640) as Claude Code speaks it: discover, list, read, and
/// every file the host fetches matches the size and digest the listing promised.
#[test]
fn skills_are_served_and_match_their_manifest() {
    use sha2::Digest;
    let t = tempfile::tempdir().unwrap();
    let env = fixture(t.path());
    let mut c = Client::spawn(&env);

    let found = c.stateless("server/discover", json!({}));
    let caps = &found["result"]["capabilities"];
    assert!(
        caps["extensions"]["io.modelcontextprotocol/skills"].is_object()
            && caps["resources"].is_object(),
        "{found}"
    );
    assert!(
        found["result"]["supportedVersions"]
            .as_array()
            .unwrap()
            .contains(&json!("2026-07-28"))
    );

    let listed = c.stateless("skills/list", json!({}))["result"].clone();
    assert_eq!(listed["resultType"], "complete");
    assert!(listed["ttlMs"].is_u64() && listed["cacheScope"].is_string());
    let skills = listed["skills"].as_array().unwrap();
    let names: Vec<&str> = skills
        .iter()
        .map(|s| s["frontmatter"]["name"].as_str().unwrap())
        .collect();
    // No brain, mail, metrics or people index in the fixture: only what its tools teach.
    assert_eq!(names, ["recall"], "{listed}");

    for s in skills {
        let uri = s["uri"].as_str().unwrap();
        let name = s["frontmatter"]["name"].as_str().unwrap();
        assert_eq!(uri, format!("skill://{name}/SKILL.md"));
        for f in s["resources"].as_array().unwrap() {
            let read = c.stateless("resources/read", json!({"uri": f["uri"]}));
            let text = read["result"]["contents"][0]["text"]
                .as_str()
                .expect("text");
            assert_eq!(read["result"]["contents"][0]["mimeType"], "text/markdown");
            assert_eq!(f["size"], text.len(), "{uri}: size");
            // Computed here, not by rmcp: the check must not share the code it checks.
            let hex: String = sha2::Sha256::digest(text.as_bytes())
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            assert_eq!(f["digest"], format!("sha256:{hex}"), "{uri}: digest");
            assert!(text.starts_with(&format!("---\nname: {name}\n")));
        }
        let got = c.stateless("skills/get", json!({"uri": uri}));
        assert_eq!(got["result"]["skill"], *s, "get agrees with list");
    }

    let unknown = c.stateless("skills/get", json!({"uri": "skill://mail/SKILL.md"}));
    assert_eq!(
        unknown["error"]["code"], -32602,
        "a skill not served is unknown: {unknown}"
    );
    let unread = c.stateless("resources/read", json!({"uri": "skill://nope/SKILL.md"}));
    assert_eq!(unread["error"]["code"], -32602);

    // A client without the extension finds the same files as resources.
    let res = c.stateless("resources/list", json!({}));
    assert_eq!(
        res["result"]["resources"][0]["uri"], "skill://recall/SKILL.md",
        "{res}"
    );
}
