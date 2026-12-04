//! The seams: a fake Gmail API in Gmail's own JSON shapes (paged lists, a
//! history log that expires), the sync on top of it, and search over the result.

use std::collections::BTreeMap;
use std::sync::Mutex;

use anyhow::Result;
use base64::Engine;
use serde_json::{Value, json};

use super::parse;
use super::search::Query;
use super::store::Store;
use super::sync::{Gmail, Options, sync};

fn b64(s: &str) -> String {
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(s)
}

struct Msg<'a> {
    id: &'a str,
    thread: &'a str,
    from: &'a str,
    to: &'a str,
    subject: &'a str,
    body: &'a str,
    labels: &'a [&'a str],
    day: i64,
}

/// A message as `messages.get?format=full` returns it: multipart/alternative,
/// the text part base64url without padding.
fn gmail_message(m: &Msg) -> Value {
    json!({
        "id": m.id, "threadId": m.thread, "historyId": "1",
        "internalDate": (1_767_225_600_000i64 + m.day * 86_400_000).to_string(),
        "labelIds": m.labels, "snippet": m.body.chars().take(40).collect::<String>(),
        "payload": {
            "mimeType": "multipart/alternative",
            "headers": [
                {"name": "From", "value": m.from}, {"name": "To", "value": m.to},
                {"name": "Subject", "value": m.subject}
            ],
            "parts": [
                {"mimeType": "text/plain", "body": {"data": b64(m.body)}},
                {"mimeType": "text/html", "body": {"data": b64(&format!("<p>{}</p>", m.body))}}
            ]
        }
    })
}

#[derive(Default)]
struct Box_ {
    messages: BTreeMap<String, Value>,
    history_id: u64,
    log: Vec<(u64, Value)>,
    /// history.list from below this answers 404, as Gmail does past retention.
    floor: u64,
    gets: usize,
}

struct Fake {
    b: Mutex<Box_>,
    page: usize,
}

impl Fake {
    fn new(msgs: &[Msg]) -> Self {
        let mut b = Box_ {
            history_id: 100,
            ..Default::default()
        };
        for m in msgs {
            b.messages.insert(m.id.into(), gmail_message(m));
        }
        Self {
            b: Mutex::new(b),
            page: 2,
        }
    }

    fn record(&self, rec: Value) {
        let mut b = self.b.lock().unwrap();
        b.history_id += 1;
        let h = b.history_id;
        let mut rec = rec;
        rec["id"] = json!(h.to_string());
        b.log.push((h, rec));
    }

    fn add(&self, m: &Msg) {
        let v = gmail_message(m);
        self.b
            .lock()
            .unwrap()
            .messages
            .insert(m.id.into(), v.clone());
        self.record(json!({"messagesAdded": [{"message": {"id": m.id, "threadId": m.thread, "labelIds": m.labels}}]}));
    }

    fn remove(&self, id: &str) {
        self.b.lock().unwrap().messages.remove(id);
        self.record(json!({"messagesDeleted": [{"message": {"id": id}}]}));
    }

    fn relabel(&self, id: &str, labels: &[&str]) {
        self.b.lock().unwrap().messages.get_mut(id).unwrap()["labelIds"] = json!(labels);
        self.record(
            json!({"labelsAdded": [{"message": {"id": id, "labelIds": labels}, "labelIds": []}]}),
        );
    }

    fn gets(&self) -> usize {
        self.b.lock().unwrap().gets
    }
}

fn hidden(v: &Value) -> bool {
    parse::label_ids(&v["labelIds"])
        .iter()
        .any(|l| l == "SPAM" || l == "TRASH")
}

impl Gmail for Fake {
    fn profile(&self) -> Result<Value> {
        let b = self.b.lock().unwrap();
        Ok(json!({"emailAddress": "Me@Example.com", "historyId": b.history_id.to_string()}))
    }

    fn labels(&self) -> Result<Value> {
        Ok(
            json!({"labels": [{"id": "INBOX", "name": "INBOX"}, {"id": "Label_7", "name": "Clients"}]}),
        )
    }

    fn list(&self, page: Option<&str>) -> Result<Value> {
        let b = self.b.lock().unwrap();
        let ids: Vec<&String> = b
            .messages
            .iter()
            .filter(|(_, v)| !hidden(v))
            .map(|(k, _)| k)
            .collect();
        let start: usize = page.map_or(0, |p| p.parse().unwrap());
        let chunk: Vec<Value> = ids
            .iter()
            .skip(start)
            .take(self.page)
            .map(|id| json!({"id": id, "threadId": b.messages[*id]["threadId"]}))
            .collect();
        let mut out = json!({"messages": chunk});
        if start + self.page < ids.len() {
            out["nextPageToken"] = json!((start + self.page).to_string());
        }
        Ok(out)
    }

    fn get(&self, id: &str, minimal: bool) -> Result<Option<Value>> {
        let mut b = self.b.lock().unwrap();
        b.gets += 1;
        Ok(b.messages.get(id).map(|v| {
            if minimal {
                json!({"id": v["id"], "threadId": v["threadId"], "labelIds": v["labelIds"]})
            } else {
                v.clone()
            }
        }))
    }

    fn history(&self, start: u64, page: Option<&str>) -> Result<Option<Value>> {
        let b = self.b.lock().unwrap();
        if start < b.floor {
            return Ok(None);
        }
        let recs: Vec<&Value> = b
            .log
            .iter()
            .filter(|(h, _)| *h > start)
            .map(|(_, r)| r)
            .collect();
        let from: usize = page.map_or(0, |p| p.parse().unwrap());
        let mut out = json!({
            "history": recs.iter().skip(from).take(self.page).collect::<Vec<_>>(),
            "historyId": b.history_id.to_string(),
        });
        if from + self.page < recs.len() {
            out["nextPageToken"] = json!((from + self.page).to_string());
        }
        Ok(Some(out))
    }
}

fn mailbox() -> Fake {
    Fake::new(&[
        Msg {
            id: "m1",
            thread: "t1",
            from: "\"Doe, Jane\" <Jane@Acme.com>",
            to: "me@example.com",
            subject: "Invoice for October",
            body: "Please find the invoice attached. Счёт за октябрь.",
            labels: &["INBOX", "UNREAD", "Label_7"],
            day: 0,
        },
        Msg {
            id: "m2",
            thread: "t1",
            from: "Me <me@example.com>",
            to: "Jane Doe <jane@acme.com>",
            subject: "Re: Invoice for October",
            body: "Thanks, paid today.\n> Please find the invoice attached.",
            labels: &["SENT"],
            day: 1,
        },
        Msg {
            id: "m3",
            thread: "t2",
            from: "News <noreply@news.io>",
            to: "me@example.com",
            subject: "Weekly digest",
            body: "Ten links about databases. token sk-ant-api03-AAAAAAAAAAAAAAAAAAAAAAAAAAAA",
            labels: &["INBOX"],
            day: 2,
        },
        Msg {
            id: "m4",
            thread: "t3",
            from: "Bob <bob@builder.org>",
            to: "me@example.com, Jane <jane@acme.com>",
            subject: "Песочница для агентов",
            body: "Обсудим песочницу в четверг?",
            labels: &["INBOX"],
            day: 3,
        },
        Msg {
            id: "m5",
            thread: "t4",
            from: "spam@bad.biz",
            to: "me@example.com",
            subject: "You won",
            body: "Click here",
            labels: &["SPAM"],
            day: 4,
        },
    ])
}

fn store() -> (tempfile::TempDir, Store) {
    let dir = tempfile::tempdir().unwrap();
    let s = Store::open(&dir.path().join("mail.db")).unwrap();
    (dir, s)
}

fn find(s: &Store, q: &str) -> Vec<String> {
    Query::parse(q, None, 1_767_225_600_000 + 10 * 86_400_000)
        .unwrap()
        .run(&s.db, 20)
        .unwrap()
        .iter()
        .map(|h| h["id"].as_str().unwrap().to_string())
        .collect()
}

fn opt() -> Options {
    Options {
        workers: 3,
        ..Default::default()
    }
}

#[test]
fn full_import_indexes_every_listed_message_and_sets_the_cursor() {
    let (_d, mut s) = store();
    let api = mailbox();
    let r = sync(&mut s, "rs", &api, &opt()).unwrap();
    assert_eq!((r.mode, r.fetched, r.pending), ("full", 4, 0));
    assert_eq!(r.history_id, Some(100));
    assert_eq!(s.count().unwrap(), 4, "spam stays out");
    let st = s.state("rs").unwrap();
    assert!(st.full_done);
    assert_eq!(st.email, "me@example.com");
    // A second run is incremental and fetches nothing.
    let r = sync(&mut s, "rs", &api, &opt()).unwrap();
    assert_eq!((r.mode, r.fetched), ("incremental", 0));
}

#[test]
fn rate_paces_gets_across_workers() {
    let (_d, mut s) = store();
    let api = mailbox();
    let t = std::time::Instant::now();
    let o = Options {
        rate: Some(40.0),
        ..opt()
    };
    assert_eq!(sync(&mut s, "rs", &api, &o).unwrap().fetched, 4);
    // Four gets, 25 ms apart, three workers or not: at least 75 ms.
    assert!(
        t.elapsed() >= std::time::Duration::from_millis(75),
        "{:?}",
        t.elapsed()
    );
}

#[test]
fn search_stems_folds_and_filters() {
    let (_d, mut s) = store();
    sync(&mut s, "rs", &mailbox(), &opt()).unwrap();
    assert_eq!(
        find(&s, "invoices")[0],
        "m1",
        "stemmed English, subject first"
    );
    assert_eq!(find(&s, "счет октябрь"), ["m1"], "ё folded, Russian stems");
    assert_eq!(find(&s, "песочнице"), ["m4"]);
    assert_eq!(find(&s, "invoice from:jane"), ["m1"]);
    assert_eq!(find(&s, "from:\"Doe, Jane\""), ["m1"]);
    assert_eq!(
        find(&s, "to:jane"),
        ["m4", "m2"],
        "operators alone: newest first"
    );
    assert_eq!(find(&s, "label:clients"), ["m1"], "user label by name");
    let hit = &Query::parse("label:clients", None, 0)
        .unwrap()
        .run(&s.db, 1)
        .unwrap()[0];
    assert!(
        hit["labels"]
            .as_array()
            .unwrap()
            .contains(&json!("Clients")),
        "user labels print by name: {}",
        hit["labels"]
    );
    assert_eq!(find(&s, "is:unread"), ["m1"]);
    assert_eq!(find(&s, "in:sent"), ["m2"]);
    assert_eq!(find(&s, "after:2026-01-03"), ["m4", "m3"]);
    assert_eq!(find(&s, "newer_than:8d before:2026-01-04"), ["m3"]);
    // Every word first; any word when all of them find nothing.
    assert_eq!(find(&s, "digest zebra"), ["m3"]);
    // Quoted lines of a reply are not indexed twice; secrets are not indexed.
    assert_eq!(find(&s, "please find"), ["m1"]);
    assert!(
        find(&s, "AAAAAAAAAAAAAAAAAAAAAAAAAAAA").is_empty(),
        "the key itself is not in the index"
    );
}

#[test]
fn incremental_applies_adds_deletes_and_label_changes() {
    let (_d, mut s) = store();
    let api = mailbox();
    sync(&mut s, "rs", &api, &opt()).unwrap();
    api.add(&Msg {
        id: "m6",
        thread: "t1",
        from: "jane@acme.com",
        to: "me@example.com",
        subject: "Re: Invoice for October",
        body: "Received, thank you",
        labels: &["INBOX"],
        day: 5,
    });
    api.remove("m3");
    api.relabel("m1", &["Label_7"]); // read and archived
    api.relabel("m4", &["TRASH"]);
    api.add(&Msg {
        id: "m7",
        thread: "t9",
        from: "x@spam.biz",
        to: "me@example.com",
        subject: "spam",
        body: "spam",
        labels: &["SPAM"],
        day: 5,
    });
    let gets = api.gets();
    let r = sync(&mut s, "rs", &api, &opt()).unwrap();
    assert_eq!(r.mode, "incremental");
    assert_eq!((r.fetched, r.relabeled, r.deleted), (1, 1, 2));
    assert_eq!(api.gets() - gets, 1, "only the new message is fetched");
    assert_eq!(r.history_id, Some(105));
    assert_eq!(find(&s, "received"), ["m6"]);
    assert!(find(&s, "digest").is_empty());
    assert!(find(&s, "песочница").is_empty(), "trashed leaves the index");
    assert!(find(&s, "is:unread").is_empty());
    assert_eq!(find(&s, "label:clients"), ["m1"]);
    // Out of the trash again: fetched back.
    api.relabel("m4", &["INBOX"]);
    let r = sync(&mut s, "rs", &api, &opt()).unwrap();
    assert_eq!(r.fetched, 1);
    assert_eq!(find(&s, "песочница"), ["m4"]);
}

#[test]
fn expired_history_resyncs_the_account() {
    let (_d, mut s) = store();
    let api = mailbox();
    sync(&mut s, "rs", &api, &opt()).unwrap();
    // Changes the log no longer holds: the cursor is past retention.
    {
        let mut b = api.b.lock().unwrap();
        b.messages.remove("m3");
        b.messages.get_mut("m1").unwrap()["labelIds"] = json!(["INBOX"]);
        b.history_id = 900;
        b.floor = 500;
    }
    api.add(&Msg {
        id: "m8",
        thread: "t8",
        from: "ann@x.org",
        to: "me@example.com",
        subject: "Contract draft",
        body: "Draft attached",
        labels: &["INBOX"],
        day: 6,
    });
    let r = sync(&mut s, "rs", &api, &opt()).unwrap();
    assert_eq!(r.mode, "resync");
    assert_eq!((r.fetched, r.deleted, r.relabeled), (1, 1, 3));
    assert_eq!(r.history_id, Some(901));
    assert!(find(&s, "digest").is_empty());
    assert!(find(&s, "is:unread").is_empty(), "labels refreshed");
    assert_eq!(find(&s, "contract"), ["m8"]);
    assert_eq!(
        sync(&mut s, "rs", &api, &opt()).unwrap().mode,
        "incremental"
    );
}

#[test]
fn a_full_import_cut_short_resumes_from_its_queue() {
    let (_d, mut s) = store();
    let api = mailbox();
    let first = Options {
        limit: Some(3),
        ..opt()
    };
    let r = sync(&mut s, "rs", &api, &first).unwrap();
    assert_eq!((r.fetched, r.pending, r.history_id), (3, 1, None));
    assert!(!s.state("rs").unwrap().full_done);
    // Mail that arrives in between is caught by history from the first cursor.
    api.add(&Msg {
        id: "m9",
        thread: "t9",
        from: "kim@y.org",
        to: "me@example.com",
        subject: "Lunch",
        body: "Lunch on Friday?",
        labels: &["INBOX"],
        day: 7,
    });
    let r = sync(&mut s, "rs", &api, &opt()).unwrap();
    assert_eq!(
        (r.mode, r.fetched, r.pending, r.history_id),
        ("full", 1, 0, Some(100))
    );
    let r = sync(&mut s, "rs", &api, &opt()).unwrap();
    assert_eq!((r.mode, r.fetched), ("incremental", 1));
    assert_eq!(find(&s, "lunch"), ["m9"]);
}

#[test]
fn accounts_are_kept_apart() {
    let (_d, mut s) = store();
    sync(&mut s, "rs", &mailbox(), &opt()).unwrap();
    sync(&mut s, "sd", &mailbox(), &opt()).unwrap();
    assert_eq!(s.count().unwrap(), 8);
    assert_eq!(find(&s, "invoice account:sd").len(), 2);
    let only = Query::parse("invoice", Some("rs"), 0)
        .unwrap()
        .run(&s.db, 10)
        .unwrap();
    assert!(only.iter().all(|h| h["account"] == "rs"));
}

#[test]
fn thread_and_people() {
    let (_d, mut s) = store();
    sync(&mut s, "rs", &mailbox(), &opt()).unwrap();
    let t = s.thread("m2", None).unwrap();
    let ids: Vec<&str> = t["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["m1", "m2"], "by any message id, oldest first");
    assert!(
        t["messages"][1]["body"]
            .as_str()
            .unwrap()
            .contains("paid today")
    );
    assert!(s.thread("nope", None).is_err());

    let people = s.people(None, None, 10).unwrap();
    let jane = &people[0];
    assert_eq!(jane["email"], "jane@acme.com");
    assert_eq!(
        (
            jane["wrote"].as_i64(),
            jane["got"].as_i64(),
            jane["two_way_threads"].as_i64()
        ),
        (Some(1), Some(1), Some(1))
    );
    assert!(
        people.iter().all(|p| p["email"] != "me@example.com"),
        "own address left out"
    );
    assert_eq!(s.people(None, Some("builder"), 10).unwrap().len(), 1);
}

#[test]
fn parse_handles_real_world_headers_and_bodies() {
    let a = parse::addresses(
        "\"Doe, Jane\" <Jane@Acme.com>, bob@x.org; Иван Петров <ivan@ya.ru>, undisclosed-recipients:;",
    );
    let emails: Vec<&str> = a.iter().map(|x| x.email.as_str()).collect();
    assert_eq!(emails, ["jane@acme.com", "bob@x.org", "ivan@ya.ru"]);
    assert_eq!(a[0].name, "Doe, Jane");
    assert_eq!(a[2].name, "Иван Петров");

    assert_eq!(parse::decode("0J_RgNC40LLQtdGC"), "Привет");
    assert_eq!(parse::decode("aGk="), "hi", "padding tolerated");

    let html_only = json!({"id": "h", "threadId": "h", "payload": {"mimeType": "text/html",
        "headers": [{"name": "subject", "value": "S"}],
        "body": {"data": b64("<html><head><style>p{}</style></head><body><p>Hello&nbsp;&amp; welcome</p><script>x()</script><br>Bye</body></html>")}}});
    let m = parse::message(&html_only);
    assert_eq!(m.subject, "S", "header names in any case");
    assert_eq!(m.body, "Hello & welcome\n\nBye");

    let with_file = json!({"id": "f", "threadId": "f", "payload": {"mimeType": "multipart/mixed", "parts": [
        {"mimeType": "text/plain", "body": {"data": b64("see file")}},
        {"mimeType": "application/pdf", "filename": "contract.pdf", "body": {"attachmentId": "A1"}}]}});
    assert_eq!(parse::message(&with_file).attachments, ["contract.pdf"]);
}

#[test]
fn attachments_are_searchable_and_filterable() {
    let (_d, mut s) = store();
    let api = Fake::new(&[]);
    let mut v = gmail_message(&Msg {
        id: "a1",
        thread: "a1",
        from: "ann@x.org",
        to: "me@example.com",
        subject: "Docs",
        body: "see attached",
        labels: &["INBOX"],
        day: 0,
    });
    v["payload"]["parts"].as_array_mut().unwrap().push(
        json!({"mimeType": "application/pdf", "filename": "nda-signed.pdf", "body": {"attachmentId": "X"}}));
    api.b.lock().unwrap().messages.insert("a1".into(), v);
    sync(&mut s, "rs", &api, &opt()).unwrap();
    assert_eq!(find(&s, "nda"), ["a1"]);
    assert_eq!(find(&s, "has:attachment"), ["a1"]);
}

#[test]
fn accounts_file_parses() {
    let a = super::parse_accounts(
        "[accounts.rs]\ngws = \"~/.config/gws-x\"\nemail = \"Me@Example.com\"\nquery = \"newer_than:3y\"\nrate = 2\n[accounts.sd]\ngws = \"/tmp/y\"\nrate = 2.5\n",
    )
    .unwrap();
    assert_eq!(a.len(), 2);
    assert_eq!(a[0].email.as_deref(), Some("me@example.com"));
    assert_eq!(a[0].query.as_deref(), Some("newer_than:3y"));
    assert_eq!(a[1].query, None);
    assert_eq!((a[0].rate, a[1].rate), (Some(2.0), Some(2.5)));
    assert!(a[0].gws_dir.ends_with(".config/gws-x") && a[0].gws_dir.is_absolute());
    assert!(super::parse_accounts("[accounts.x]\nemail = \"a@b\"\n").is_err());
}
