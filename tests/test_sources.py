"""The sources index as the scrapers write it and the Rust binary reads it.

Python writes (SourceIndex: upsert_one / upsert_video / upsert_maker), Rust reads
(`solograph sources ...`, the MCP tools, `solograph http`). The tables are the
contract, so the read tests go through the real binary on rows the real Python
code wrote — not through a second Python reader that could drift from it.
"""

from __future__ import annotations

import sqlite3

from codegraph_mcp.models import MakerProfile, SourceDoc, VideoDoc
from codegraph_mcp.sources import SourceIndex


def _idx(tmp_path):
    return SourceIndex(sources_root=str(tmp_path))


def _rows(tmp_path, sql, *params):
    with sqlite3.connect(tmp_path / "search.db") as db:
        return db.execute(sql, params).fetchall()


def _doc(doc_id, title, content, popularity=0, source="telegram"):
    return SourceDoc(
        doc_id=doc_id,
        source_type=f"{source}-post",
        source_name=source,
        title=title,
        content=content,
        url=f"https://t.me/x/{doc_id}",
        created="2026-03-01",
        popularity=popularity,
    )


def _video(video_id="abcdefghijk", title="Pricing a SaaS", description="How to set SaaS pricing tiers"):
    return VideoDoc(
        doc_id=f"yt:{video_id}",
        video_id=video_id,
        title=title,
        url=f"https://www.youtube.com/watch?v={video_id}",
        source_name="@indiechannel",
        description=description,
        created="2026-02-01",
    )


def _chunks(*texts):
    return [
        {"text": t, "chunk_index": i, "chapter": f"ch{i}", "start_time": f"0:{i}0", "start_seconds": i * 10.0}
        for i, t in enumerate(texts)
    ]


# ── what the writers rely on (Python only) ────────────────────────


def test_a_document_is_written_once_and_known(tmp_path):
    idx = _idx(tmp_path)
    assert idx.upsert_one("telegram", _doc("p1", "Bootstrapped to 10k MRR", "no investors, just customers")) is True
    assert idx.upsert_one("telegram", _doc("p1", "Bootstrapped to 10k MRR", "edited")) is False
    assert idx.exists("telegram", "p1")
    assert not idx.exists("youtube", "p1")
    assert idx.get_all_urls("telegram") == {"https://t.me/x/p1"}


def test_auto_tags_come_from_keywords_not_embeddings(tmp_path):
    idx = _idx(tmp_path)
    tags = dict(idx.auto_tag_video("Building AI agents that automate support", "LLM agent workflows"))
    assert "AI agents and automation" in tags
    assert idx.auto_tag_video("Grandma's borscht recipe", "beets, cabbage, dill") == []


def test_reindexing_a_video_replaces_its_chunks(tmp_path):
    idx = _idx(tmp_path)
    idx.upsert_video("youtube", _video(), _chunks("old words here", "second"))
    idx.upsert_video("youtube", _video(), _chunks("fresh transcript"))
    assert idx.video_exists("youtube", "abcdefghijk")
    chunks = _rows(tmp_path, "SELECT count(*) FROM docs WHERE json_extract(meta, '$.type') = 'video_chunk'")
    assert chunks == [(1,)]


def test_a_maker_is_written_once(tmp_path):
    idx = _idx(tmp_path)
    maker = MakerProfile(username="jane", name="Jane Roe", headline="Building invoicing for freelancers")
    assert idx.upsert_maker("producthunt", maker) is True
    assert idx.upsert_maker("producthunt", maker) is False
    assert idx.maker_count("producthunt") == 1


# ── Python writes, the binary reads ───────────────────────────────


def test_a_written_document_is_found_by_the_binary(tmp_path, read):
    idx = _idx(tmp_path)
    idx.upsert_one("telegram", _doc("p1", "Churn", "reduce churn with annual plans"))
    idx.upsert_one("trustmrr", _doc("p2", "Churn", "reduce churn", source="trustmrr"))
    hits = read("sources", "search", "annual plans")
    assert hits[0]["doc_id"] == "p1" and hits[0]["source_name"] == "telegram"
    assert {"title", "url", "content", "score"} <= hits[0].keys()
    assert [h["doc_id"] for h in read("sources", "search", "churn", "-s", "trustmrr")] == ["p2"]


def test_popularity_written_here_breaks_a_tie_there(tmp_path, read):
    idx = _idx(tmp_path)
    idx.upsert_one("producthunt", _doc("a", "Invoice tool", "invoice generator", popularity=3, source="producthunt"))
    idx.upsert_one("producthunt", _doc("b", "Invoice tool", "invoice generator", popularity=900, source="producthunt"))
    for i in range(3):  # FTS5 scores a term found in half the corpus as 0
        idx.upsert_one("producthunt", _doc(f"f{i}", "Other", "unrelated", source="producthunt"))
    assert read("sources", "search", "invoice generator")[0]["doc_id"] == "b"


def test_video_chunks_come_back_once_per_video_with_a_timestamp(tmp_path, read):
    idx = _idx(tmp_path)
    assert idx.upsert_video("youtube", _video(), _chunks("intro talk", "tiered pricing anchors", "pricing pages")) == 3
    # 14,446 of the migrated chunks had "start_time" and no "start_seconds".
    idx.upsert_video(
        "youtube", _video("bbbbbbbbbbb", "Anchors"), [{"text": "anchoring", "chunk_index": 0, "start_time": "1:02:03"}]
    )
    hits = read("sources", "search", "pricing")
    assert len(hits) == 1
    assert hits[0]["url"].endswith(("&t=10s", "&t=20s")) and hits[0]["chapter"] in {"ch1", "ch2"}
    assert read("sources", "search", "anchoring")[0]["url"].endswith("&t=3723s")


def test_one_long_video_does_not_crowd_out_the_others(tmp_path, read):
    idx = _idx(tmp_path)
    idx.upsert_video("youtube", _video("aaaaaaaaaaa", "Agents course"), _chunks(*["ai agents ai agents"] * 30))
    idx.upsert_video("youtube", _video("bbbbbbbbbbb", "Short clip"), _chunks("ai agents in one line"))
    hits = read("sources", "search", "ai agents", "-s", "youtube", "-n", "2")
    assert {h["video_id"] for h in hits} == {"aaaaaaaaaaa", "bbbbbbbbbbb"}


def test_tags_and_related_videos(tmp_path, read):
    idx = _idx(tmp_path)
    idx.upsert_video("youtube", _video("aaaaaaaaaaa", "AI agents for pricing", "agent automation, SaaS pricing"), [])
    idx.upsert_video("youtube", _video("bbbbbbbbbbb", "Agents that automate ops", "AI agent automation"), [])
    idx.upsert_video("youtube", _video("ccccccccccc", "Borscht", "soup"), [])
    assert "AI agents and automation" in {t["name"] for t in read("sources", "tags")}
    assert [r["video_id"] for r in read("sources", "related", "aaaaaaaaaaa")] == ["bbbbbbbbbbb"]


def test_a_maker_is_found_with_a_profile_url(tmp_path, read):
    idx = _idx(tmp_path)
    idx.upsert_maker("producthunt", MakerProfile(username="jane", name="Jane", headline="Invoicing for freelancers"))
    assert read("sources", "search", "invoicing freelancers")[0]["url"] == "https://www.producthunt.com/@jane"


def test_list_then_delete(tmp_path, read):
    idx = _idx(tmp_path)
    idx.upsert_one("telegram", _doc("p1", "a", "alpha"))
    idx.upsert_video("youtube", _video(), _chunks("beta"))
    listed = {s["source"]: s for s in read("sources", "list")}
    assert listed["telegram"]["count"] == 1
    assert listed["youtube"]["videos"] == 1 and listed["youtube"]["video_chunks"] == 1
    assert idx.delete_source("telegram") is True
    assert read("sources", "search", "alpha") == []
    assert [s["source"] for s in read("sources", "list")] == ["youtube"]


def test_browser_protects_output(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from codegraph_mcp.cli_sources import scrape_ph_browser_cmd
    from codegraph_mcp.scrapers import producthunt_browser as browser

    output = tmp_path / "products.jsonl"
    output.write_text('{"slug":"a"}\n')
    calls = []
    monkeypatch.setattr(browser, "run_ph_browser_scraper", lambda **kw: calls.append(kw) or [{"slug": "b"}])
    result = CliRunner().invoke(scrape_ph_browser_cmd, ["--mode", "discover", "-o", str(output)])
    assert output.read_text() == '{"slug":"a"}\n'
    assert result.exit_code and not calls


def test_resume_enriches_next_slug(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from click.testing import CliRunner

    from codegraph_mcp.cli_sources import scrape_ph_browser_cmd
    from codegraph_mcp.scrapers import producthunt_browser as browser

    manager = AsyncMock()
    monkeypatch.setitem(sys.modules, "playwright.async_api", SimpleNamespace(async_playwright=lambda: manager))
    monkeypatch.setattr(browser, "_wait_for_cf", AsyncMock(return_value=True))
    seen = []

    async def scrape(page, slug):
        seen.append(slug)
        return {"slug": slug, "name": slug}

    monkeypatch.setattr(browser, "_scrape_product", scrape)
    source, output = tmp_path / "source", tmp_path / "output"
    source.write_text('{"slug":"a"}\n{"slug":"b"}\n{"slug":"c"}\n')
    for _ in range(2):
        result = CliRunner().invoke(
            scrape_ph_browser_cmd, ["--mode", "enrich", "-s", str(source), "-o", str(output), "--resume", "-n", "1"]
        )
        assert result.exit_code == 0, result.exception
    assert seen == ["a", "b"]
    assert output.read_text().count('"browser"') == 2


def test_merge_includes_discovery(tmp_path, monkeypatch):
    import os
    import subprocess
    import sys
    from pathlib import Path

    raw = tmp_path / "ph/raw"
    raw.mkdir(parents=True)
    (raw / "ph_2026_browser.jsonl").write_text('{"slug":"only","_source":"browser"}\n')
    monkeypatch.setenv("SOLO_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    stub = tmp_path / "uv"
    stub.write_text(f'#!/bin/bash\nshift 2\nexec "{sys.executable}" "$@"\n')
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    subprocess.run(["bash", Path(__file__).parents[1] / "scripts/ph-pipeline.sh", "merge"], check=True)
    assert '"only"' in (tmp_path / "ph/final/ph_2026_merged.jsonl").read_text()


def test_unicode_jsonl_resume(tmp_path, monkeypatch):
    from codegraph_mcp.scrapers import producthunt as ph

    monkeypatch.setattr(ph, "_get_token", lambda *_: "stub")
    path = str(tmp_path / "resume")
    items = [{"slug": "a", "description": "x\u2028y\u2029z\u0085!"}]
    ph._save_jsonl(items, path)
    assert ph.run_ph_scraper(days=0, resume_path=path) == items


def _stub_scrapy(monkeypatch):
    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "scrapy", SimpleNamespace(Spider=object))
    from codegraph_mcp.scrapers import base

    return base


def test_spider_timeout_keeps_partial_feed(monkeypatch):
    import re
    import subprocess

    base = _stub_scrapy(monkeypatch)
    run = subprocess.run

    def fake_spider(cmd, **kwargs):
        path = re.search(r'FEEDS"\] = \{"([^"]+)', cmd[-1])[1]
        script = f'import time; open({path!r}, "w").write("{{}}\\n{{}}\\n"); time.sleep(5)'
        return run([cmd[0], "-c", script], **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_spider)
    assert base.run_spider(base.BaseSourceSpider, timeout=1) == [{}, {}]


def test_refresh_oldest_revenue(monkeypatch, tmp_path):
    from datetime import date

    from codegraph_mcp.indexers.trustmrr import TrustMRRIndexer

    base = _stub_scrapy(monkeypatch)
    monkeypatch.setenv("SOURCES_ROOT", str(tmp_path))
    indexer = TrustMRRIndexer()
    item = {"slug": "old", "name": "Old", "revenue_30d": "$1"}
    indexer.import_items([item] + [dict(item, slug=str(i)) for i in range(40)])
    with sqlite3.connect(tmp_path / "search.db") as db:
        db.execute("UPDATE docs SET meta=json_set(meta,'$.created','2001-01-01')")
        db.execute("UPDATE docs SET meta=json_set(meta,'$.created','2000-01-01') WHERE meta LIKE '%/old%'")

    def spider(cls, **kw):
        assert "old" not in kw["skip_slugs"]
        assert len(kw["skip_slugs"]) == 31
        assert kw["timeout"] > 750
        return [dict(item, revenue_30d="$9")]

    monkeypatch.setattr(base, "run_spider", spider)
    indexer.run(limit=500)
    today = date.today().isoformat()
    title, created, meta = _rows(
        tmp_path,
        "SELECT title, json_extract(meta, '$.created'), meta FROM docs JOIN fts ON fts.rowid=docs.id WHERE meta LIKE '%/old%'",
    )[0]
    assert created == today
    assert "$9" in title and f"as of {today}" in meta


def test_search_errors_stay_pending(monkeypatch, tmp_path):
    import runpy
    import sys
    import urllib.request
    from pathlib import Path
    from unittest.mock import Mock

    monkeypatch.setenv("HOME", str(tmp_path))
    profiles = tmp_path / "data/ph/profiles"
    profiles.mkdir(parents=True)
    (profiles / "ph_2026_profiles.jsonl").write_text(
        "".join(f'{{"username":"{i}","points":7,"headline":"test"}}\n' for i in range(6))
    )
    search = Mock(side_effect=OSError("offline"))
    monkeypatch.setattr(urllib.request, "urlopen", search)
    monkeypatch.setattr(sys, "argv", ["search", "--delay", "0"])
    runpy.run_path(str(Path(__file__).parents[1] / "scripts/enrich-linkedin.py"))["main"]()
    assert not (profiles / "ph_2026_linkedin_enriched.jsonl").read_text()
    assert search.call_count == 5


def test_error_pages_stay_pending(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from codegraph_mcp.scrapers import producthunt_browser as browser

    monkeypatch.setattr(browser, "_wait_for_cf", AsyncMock(return_value=True))
    page = AsyncMock()
    page.goto.return_value = SimpleNamespace(status=200)
    page.evaluate.return_value = {"ogTitle": "Error"}
    for scrape in (browser._scrape_profile, browser._scrape_product):
        assert asyncio.run(scrape(page, "example")) is None
        page.goto.return_value.status = 404
        assert asyncio.run(scrape(page, "example"))["gone"]
        page.goto.return_value.status = 200
