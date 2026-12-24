//! The server's own skills, served over MCP (the skills extension, SEP-2640): how to
//! use solograph's tools well travels with the binary to every client that reads it.
//!
//! Each skill is one `SKILL.md` under `rust/solograph/skills/<name>/`, compiled in.
//! A skill is served only when the tool it teaches is: no mail index, no `mail` skill.
//! Clients without the extension still find the same files through `resources/list`.
//! The instructions sent at connect live here too: what the client is told, in one module.

use rmcp::ErrorData;
use rmcp::model::{
    CacheScope, GetSkillResult, JsonObject, ListResourcesResult, ListSkillsResult,
    ReadResourceResult, Resource, ResourceContents, ServerCapabilities, Skill, SkillFrontmatter,
    SkillResource, SkillResources,
};

/// How long a client may keep a listing or a file: the files change only with the binary.
pub const TTL_MS: u64 = 300_000;

/// What the client is told at connect. With tool search on (Claude Code's
/// default) the agent sees only tool names and this text until it loads a tool,
/// so it says when to reach for each one, search words first.
const INSTRUCTIONS: &str =
    "solograph searches this user's own past work, offline. Before answering \
from scratch, search it when the request leans on something earlier: \"as we did\", \"what did \
we decide\", \"that script\", a name or id from before.
- session_search: past Claude Code conversations, every prompt and answer (decisions, commands, \
paths, ids). The session you are in is left out.
- kb_search: the user's notes and wiki (markdown).
- symbol_search: where a function or class is defined, across all the user's repositories; with \
`mode: \"map\"` and a `project`, that repository's files ranked for a question, each with its \
signatures: one call to find where to look in a repository you do not know.
- source_search: indexed YouTube talks, Telegram, ProductHunt, TrustMRR.
- project_info: the user's projects: the list, one project's stack and layers, who uses a package.
Matching is by words (BM25 over Russian and English stems), not by meaning: use the words the \
text itself would contain, and try the other language when nothing comes back.
How to use each family well is this server's skills (recall, brain, mail, metrics, people: \
the ones whose tools are here), also readable as resources at skill://<name>/SKILL.md.";

/// Added to INSTRUCTIONS when brain_start is served.
const BRAIN_INSTRUCTIONS: &str = "This KB is a brain: call brain_start once before work on the user's \
projects, notes, decisions, tasks or clients (the map of what lives where), and capture to leave \
a decision, finding or handoff for later sessions and other agents.";

/// Added when a mail index exists.
const MAIL_INSTRUCTIONS: &str = "- mail_search: the user's Gmail boxes, a local index (from: to: label: is: after: newer_than: work; subject: and OR do not); \
mail_people: correspondents; mail_graph: a person's contacts, first contact, or the chain between two; \
mail_inbox: what matters now and a plan for the rest; \
mail_attachment: list or fetch an attachment. \
Read-only toward the mailbox (fetching an attachment writes only to a local folder): act on the returned message ids with gws.";

/// Added when the people graph exists.
const PEOPLE_INSTRUCTIONS: &str = "- people_search: the user's people graph (LinkedIn, Telegram, WhatsApp, mail, \
event guests): a person by name, company, place or the event they met at; warm before cold; how to write \
to them (comms) and their time zone.";

/// Added when the metrics db exists.
const METRICS_INSTRUCTIONS: &str = "- metrics_digest: what moved in the user's product numbers (site traffic, \
stores, retention, search console, mail) on the latest day; metrics_query: a metric's series; hypotheses: \
the analytics-loop's bets with the current value against the baseline; youtube_fresh: fresh videos and \
whether a short took off. Local, read-only; never sum families (traffic is sampled people-days, store is exact).";

/// Tools on, resources on (the skill files), and the skills extension declared.
pub fn capabilities() -> ServerCapabilities {
    ServerCapabilities::builder()
        .enable_resources()
        .enable_skills()
        .enable_tools()
        .build()
}

/// The connect text: the core tools, then one paragraph per family this server serves.
pub fn instructions(has_tool: impl Fn(&str) -> bool) -> String {
    let mut text = INSTRUCTIONS.to_string();
    for (tool, more) in [
        ("mail_search", MAIL_INSTRUCTIONS),
        ("metrics_digest", METRICS_INSTRUCTIONS),
        ("people_search", PEOPLE_INSTRUCTIONS),
        ("brain_start", BRAIN_INSTRUCTIONS),
    ] {
        if has_tool(tool) {
            text = format!("{text}\n{more}");
        }
    }
    text
}

pub fn resources(has_tool: impl Fn(&str) -> bool) -> ListResourcesResult {
    let items = served(has_tool)
        .map(|f| {
            Resource::new(f.uri(), f.name)
                .with_description(f.description())
                .with_mime_type("text/markdown")
                .with_size(f.text.len() as u64)
        })
        .collect();
    ListResourcesResult::with_all_items(items)
}

pub fn read(has_tool: impl Fn(&str) -> bool, uri: String) -> Result<ReadResourceResult, ErrorData> {
    let file = find(has_tool, &uri)
        .ok_or_else(|| ErrorData::invalid_params(format!("no resource {uri}"), None))?;
    let text = ResourceContents::text(file.text, uri).with_mime_type("text/markdown");
    Ok(ReadResourceResult::new(vec![text])
        .with_ttl_ms(TTL_MS)
        .with_cache_scope(CacheScope::Private))
}

pub fn list(has_tool: impl Fn(&str) -> bool) -> ListSkillsResult {
    let mut r = ListSkillsResult::with_all_items(served(has_tool).map(SkillFile::entry).collect());
    r.ttl_ms = Some(TTL_MS);
    // The listing depends on which indexes exist on this machine.
    r.cache_scope = Some(CacheScope::Private);
    r
}

pub fn get(has_tool: impl Fn(&str) -> bool, uri: &str) -> Result<GetSkillResult, ErrorData> {
    let file = find(has_tool, uri)
        .ok_or_else(|| ErrorData::invalid_params(format!("no skill {uri}"), None))?;
    Ok(GetSkillResult::new(file.entry())
        .with_ttl_ms(TTL_MS)
        .with_cache_scope(CacheScope::Private))
}

/// One compiled-in `SKILL.md`.
pub struct SkillFile {
    pub name: &'static str,
    pub text: &'static str,
    /// The tool the skill teaches: served only when the server serves this tool.
    needs: &'static str,
}

pub const SKILLS: [SkillFile; 5] = [
    SkillFile {
        name: "recall",
        text: include_str!("../skills/recall/SKILL.md"),
        needs: "session_search",
    },
    SkillFile {
        name: "brain",
        text: include_str!("../skills/brain/SKILL.md"),
        needs: "brain_start",
    },
    SkillFile {
        name: "mail",
        text: include_str!("../skills/mail/SKILL.md"),
        needs: "mail_search",
    },
    SkillFile {
        name: "metrics",
        text: include_str!("../skills/metrics/SKILL.md"),
        needs: "metrics_digest",
    },
    SkillFile {
        name: "people",
        text: include_str!("../skills/people/SKILL.md"),
        needs: "people_search",
    },
];

impl SkillFile {
    pub fn uri(&self) -> String {
        format!("skill://{}/SKILL.md", self.name)
    }

    /// The YAML header, field for field: a host compares it with the file it reads.
    fn header(&self) -> JsonObject {
        let head = self
            .text
            .strip_prefix("---\n")
            .and_then(|rest| rest.split_once("\n---\n"))
            .map_or("", |(head, _)| head);
        serde_yaml::from_str(head).unwrap_or_default()
    }

    pub fn description(&self) -> String {
        let h = self.header();
        h.get("description")
            .and_then(|d| d.as_str())
            .unwrap_or_default()
            .to_string()
    }

    /// One entry of `skills/list`: the URI, the header, and the manifest a host checks
    /// every read against (size in bytes, SHA-256).
    fn entry(&self) -> Skill {
        let mut extra = self.header();
        extra.remove("name");
        extra.remove("description");
        let mut fm = SkillFrontmatter::new(self.name, self.description());
        fm.extra = extra;
        let file = SkillResource::from_bytes(self.uri(), self.text.as_bytes());
        Skill::new(self.uri(), fm, SkillResources::Files(vec![file]))
    }
}

/// The skills this server serves, given which tools it serves.
pub fn served(has_tool: impl Fn(&str) -> bool) -> impl Iterator<Item = &'static SkillFile> {
    SKILLS.iter().filter(move |s| has_tool(s.needs))
}

/// The served skill whose `SKILL.md` has this URI.
fn find(has_tool: impl Fn(&str) -> bool, uri: &str) -> Option<&'static SkillFile> {
    served(has_tool).find(|s| s.uri() == uri)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_skill_is_valid_and_named_like_its_folder() {
        for f in &SKILLS {
            assert_eq!(
                f.header()["name"],
                f.name,
                "{}: name matches the folder",
                f.name
            );
            let d = f.description();
            assert!(d.len() > 40 && d.len() < 1024, "{}: description", f.name);
            f.entry().validate().unwrap();
        }
    }

    #[test]
    fn a_skill_follows_its_tool() {
        let names = |has: &dyn Fn(&str) -> bool| served(has).map(|s| s.name).collect::<Vec<_>>();
        assert_eq!(names(&|t| t == "session_search"), ["recall"]);
        assert_eq!(names(&|_| true).len(), SKILLS.len());
        assert!(get(|_| false, "skill://recall/SKILL.md").is_err());
    }
}
