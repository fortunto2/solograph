"""scripts/refresh-status.sh against synthetic logs.

The check answers "is the nightly refresh refreshing?". Review of 28 Oct 2026: it
took the last "done" line of any scope, so a manual run over one project after a
failed nightly read as OK while 73 of 77 projects went unrefreshed.
"""

from __future__ import annotations

import datetime as dt
import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "refresh-status.sh"


def stamp(hours_ago: float) -> str:
    return (dt.datetime.now() - dt.timedelta(hours=hours_ago)).strftime("%Y-%m-%dT%H:%M:%S")


def whole(hours_ago: float, scanned: int = 3, unchanged: int = 70) -> list[str]:
    t = stamp(hours_ago)
    return [
        f"{t} done — scanned {scanned}, unchanged {unchanged}, failed 0 (scope: whole registry)",
        f"{t} sessions — 3 read, 900 indexed, 600 archived, 0 failed",
    ]


def status(tmp_path: Path, lines: list[str]) -> tuple[int, str]:
    log = tmp_path / "refresh.log"
    log.write_text("\n".join(lines) + "\n")
    r = subprocess.run(
        ["bash", str(SCRIPT)],
        capture_output=True,
        text=True,
        env={**os.environ, "SOLOGRAPH_REFRESH_LOG": str(log)},
        check=False,
    )
    return r.returncode, r.stdout.strip()


def test_a_recent_whole_run_is_ok(tmp_path):
    code, out = status(tmp_path, whole(2))
    assert code == 0 and out.startswith("OK"), out


def test_a_failed_nightly_is_not_hidden_by_a_later_scoped_run(tmp_path):
    # As the real log of 28 Oct: nightly failed at 04:10, a scoped run at 09:31,
    # which syncs sessions too.
    lines = [
        *whole(26),
        f"{stamp(5)} FAILED reading /x/registry.yaml",
        f"{stamp(1)} done — scanned 1, unchanged 3, failed 0 (scope: /w/life2film/.solograph.yaml)",
        f"{stamp(1)} sessions — 0 read, 977 indexed, 638 archived, 0 failed",
    ]
    code, out = status(tmp_path, lines)
    assert code == 1 and out.startswith("FAIL"), out


def test_an_old_whole_run_with_a_recent_scoped_one_is_stale(tmp_path):
    lines = [
        *whole(240),
        f"{stamp(1)} done — scanned 1, unchanged 3, failed 0 (scope: SOLOGRAPH_SCOPE)",
        f"{stamp(1)} sessions — 0 read, 977 indexed, 638 archived, 0 failed",
    ]
    code, out = status(tmp_path, lines)
    assert code == 1 and out.startswith("STALE"), out


def test_a_run_that_looked_at_nothing_fails(tmp_path):
    code, out = status(tmp_path, whole(2, scanned=0, unchanged=0))
    assert code == 1 and "no project" in out, out


def test_a_missing_session_sync_fails(tmp_path):
    code, out = status(tmp_path, whole(2)[:1])
    assert code == 1 and "session" in out, out


def nightly(tmp_path: Path, fail: bool) -> tuple[int, str, str]:
    cli = tmp_path / ".solo/bin/solograph"
    cli.parent.mkdir(parents=True)
    cli.write_text("""#!/bin/bash
echo "$*" >> "$HOME/calls"
case "$1" in
sync-sessions) echo "sessions — 1 read, 0 failed";;
registry) [ "$FAIL" = True ] && exit 1
    echo "app|$HOME/app"
    echo "gone|$HOME/gone";;
esac
""")
    cli.chmod(0o755)
    sysctl = cli.with_name("sysctl")
    sysctl.write_text("#!/bin/bash\nif [ $2 = hw.ncpu ]; then echo 2; else echo '2 0'; fi\n")
    sysctl.chmod(0o755)
    (tmp_path / "app").mkdir()
    (tmp_path / "app/.git").touch()
    log = tmp_path / "startups/shared/solograph/.refresh.log"
    log.parent.mkdir(parents=True)
    result = subprocess.run(
        ["bash", str(SCRIPT.with_name("refresh-changed.sh"))],
        cwd=tmp_path,
        env={"HOME": str(tmp_path), "PATH": f"{cli.parent}:/usr/bin:/bin", "FAIL": str(fail)},
        check=False,
    )
    return result.returncode, (tmp_path / "calls").read_text(), log.read_text()


def test_sync_before_registry_failure(tmp_path):
    code, calls, log = nightly(tmp_path, True)
    assert code == 1 and calls.startswith("sync-sessions\nregistry")
    assert "sessions —" in log


def test_worktree_and_skipped_count(tmp_path):
    code, calls, log = nightly(tmp_path, False)
    assert code == 0 and "scan --project app" in calls
    assert "failed 0, skipped 1 (scope: whole registry)" in log
    assert log.index("done —") < log.index("sessions —")


def test_missing_names(tmp_path):
    lines = whole(1)
    lines[0] += " missing: video, studio"
    assert "missing: video, studio" in status(tmp_path, lines)[1]
