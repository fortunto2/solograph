"""A YouTube 429 is not "this video has no transcript".

Measured on 28 Oct 2026: a refresh of 45 channels found 225 videos and reported
111 as "No transcript available". A probe of one of them showed English
subtitles listed and the download refused with HTTP 429 Too Many Requests —
the burst had rate-limited the IP. Those videos are retried on the next run
(nothing is written for them), but the summary has to say which it was.
"""

from __future__ import annotations

import json
import subprocess

from codegraph_mcp.indexers import youtube


def _fake_run(stderr_for_subs: str):
    def run(cmd, **kwargs):
        if "-j" in cmd:
            meta = {"title": "t", "channel": "c", "uploader_id": "@c", "description": "", "duration": 60}
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(meta), stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=stderr_for_subs)

    return run


def test_a_429_on_subtitles_is_reported_as_rate_limited(monkeypatch, tmp_path):
    monkeypatch.setattr(youtube, "VTT_DIR", tmp_path)
    monkeypatch.setattr(
        subprocess,
        "run",
        _fake_run("ERROR: Unable to download video subtitles for 'en': HTTP Error 429: Too Many Requests"),
    )
    meta = youtube.fetch_video_metadata("HKNpCwG3nlc")
    assert meta["transcript"] == ""
    assert meta["rate_limited"] is True


def test_a_429_inside_a_video_id_is_not_a_rate_limit(monkeypatch, tmp_path):
    monkeypatch.setattr(youtube, "VTT_DIR", tmp_path)
    monkeypatch.setattr(subprocess, "run", _fake_run("ERROR: [youtube] x429yQ: Video unavailable"))
    assert youtube.fetch_video_metadata("x429yQabcde")["rate_limited"] is False


def test_a_video_without_subtitles_is_not_rate_limited(monkeypatch, tmp_path):
    monkeypatch.setattr(youtube, "VTT_DIR", tmp_path)
    monkeypatch.setattr(subprocess, "run", _fake_run("WARNING: There are no subtitles for the requested languages"))
    meta = youtube.fetch_video_metadata("abcdefghijk")
    assert meta["rate_limited"] is False


def test_subtitle_downloads_are_paced(monkeypatch, tmp_path):
    seen = []

    def run(cmd, **kwargs):
        seen.append(cmd)
        return _fake_run("")(cmd, **kwargs)

    monkeypatch.setattr(youtube, "VTT_DIR", tmp_path)
    monkeypatch.setattr(subprocess, "run", run)
    youtube.fetch_video_metadata("abcdefghijk")
    subs = [c for c in seen if "--skip-download" in c]
    assert subs and "--sleep-subtitles" in subs[0]


def test_a_429_on_the_metadata_call_is_rate_limited_too(monkeypatch, tmp_path):
    # Review 28 Oct: a refused `yt-dlp -j` returned the empty result with
    # rate_limited False, so a blocked IP still read as "no transcript".
    def run(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd, 1, stdout="", stderr="ERROR: [youtube] x: HTTP Error 429: Too Many Requests"
        )

    monkeypatch.setattr(youtube, "VTT_DIR", tmp_path)
    monkeypatch.setattr(subprocess, "run", run)
    assert youtube.fetch_video_metadata("abcdefghijk")["rate_limited"] is True


def test_bot_check_stops_listing_and_metadata(monkeypatch, tmp_path):
    import pytest

    from codegraph_mcp import sources

    calls = []

    def refuse(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 1, "", "Sign in to confirm you're not a bot")

    monkeypatch.setattr(sources, "SourceIndex", lambda: None)
    monkeypatch.setattr(youtube, "VTT_DIR", tmp_path)
    monkeypatch.setattr(youtube, "check_ytdlp", lambda: True)
    monkeypatch.setattr(youtube, "check_searxng", lambda _: False)
    monkeypatch.setattr(subprocess, "run", refuse)
    indexer = youtube.YouTubeIndexer()
    for method, inputs in [(indexer.run, ["a", "b"]), (indexer.index_url, ["https://youtu.be/abcdefghijk"] * 2)]:
        calls.clear()
        with pytest.raises(SystemExit) as exc:
            method(inputs, dry_run=True)
        assert exc.value.code and len(calls) == 1
    assert "-j" in calls[0]
    assert not youtube.is_refusal("Sign in to confirm your age")
