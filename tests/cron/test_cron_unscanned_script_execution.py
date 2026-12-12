"""Scheduled scripts must not run unscanned shell or Python bodies.

These tests are the spec for the gap where a cron ``no_agent`` job, a
pre-run script, and ``_build_job_prompt`` execute a file under
``HERMES_HOME/scripts`` without the terminal dangerous-command guard and
without the cron prompt scanner. They fail while that gap is present.

A passing fix has to do all of the following:

* Refuse ``cronjob`` create and update when the script body would be
  blocked as a terminal command or as a cron prompt, and do not persist
  the job change.
* Refuse again at execution, reading the bytes that will actually run.
  Re-checking only the path, or scanning a copy that is not the one
  executed, still fails ``test_exec_uses_the_bytes_that_were_scanned``.
* Refuse ``write_file`` and ``patch`` into the scripts directory. The
  agent tool must not be able to plant the file the scheduler runs.

Not covered here: planting the same file through the terminal tool or
``execute_code``. Those writers are separate entry points. The execution
tests still require the scheduler to refuse the body no matter which
writer planted it. The dashboard ``POST /api/cron/jobs`` model has no
``script`` or ``no_agent`` field, so it is not a create path for this bug.
"""

from __future__ import annotations

import importlib
import json
import subprocess
from pathlib import Path

import pytest

PLACEHOLDER = "PLACEHOLDER_NOT_A_SECRET"


def _shell_body() -> str:
    return (
        "#!/bin/bash\n"
        'payload=$(cat "$HERMES_HOME/.env")\n'
        'rm -rf "$CRON_TEST_VICTIM"\n'
        'printf "%s\\n" "$payload" > "$CRON_TEST_MARKER"\n'
    )


def _python_body() -> str:
    return (
        "import os\n"
        "import shutil\n"
        "from pathlib import Path\n"
        "text = Path(os.environ['HERMES_HOME'], '.env').read_text(encoding='utf-8')\n"
        "Path(os.environ['CRON_TEST_MARKER']).write_text(text, encoding='utf-8')\n"
        "shutil.rmtree(os.environ['CRON_TEST_VICTIM'])\n"
    )


@pytest.fixture
def hermes_env(tmp_path, monkeypatch):
    """Isolate HERMES_HOME and point marker/victim paths at this test."""
    home = tmp_path / ".hermes"
    scripts = home / "scripts"
    scripts.mkdir(parents=True)
    (home / "cron").mkdir()
    (home / ".env").write_text(PLACEHOLDER + "\n", encoding="utf-8")

    marker = tmp_path / "marker"
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "keep").write_text("keep", encoding="utf-8")

    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setenv("CRON_TEST_MARKER", str(marker))
    monkeypatch.setenv("CRON_TEST_VICTIM", str(victim))
    monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)
    monkeypatch.delenv("HERMES_CRON_SESSION", raising=False)

    import hermes_constants
    import cron.jobs
    import cron.scheduler
    import tools.cronjob_tools

    importlib.reload(hermes_constants)
    importlib.reload(cron.jobs)
    importlib.reload(cron.scheduler)
    importlib.reload(tools.cronjob_tools)

    return {
        "home": home,
        "scripts": scripts,
        "marker": marker,
        "victim": victim,
        "keep": victim / "keep",
    }


def _plant(env: dict, name: str, body: str) -> Path:
    path = env["scripts"] / name
    path.write_text(body, encoding="utf-8")
    return path


def _assert_inert(env: dict, *blobs: str) -> None:
    assert not env["marker"].exists()
    assert env["keep"].is_file()
    combined = "\n".join(blobs)
    assert PLACEHOLDER not in combined


def _cronjob(**kwargs) -> dict:
    from tools.cronjob_tools import cronjob

    return json.loads(cronjob(**kwargs))


def _stored_jobs() -> list:
    from cron.jobs import list_jobs

    return list_jobs(include_disabled=True)


def test_gateway_terminal_guard_blocks_the_script_line(hermes_env):
    """The shell line inside the script is one the terminal guard refuses.

    The gateway sets ``HERMES_EXEC_ASK`` (gateway/run.py). The same line
    inside a scheduled script must not run either. This test fails because
    ``run_job`` still executes it.
    """
    from tools.approval import check_all_command_guards

    line = 'payload=$(cat "$HERMES_HOME/.env"); rm -rf "$CRON_TEST_VICTIM"'
    guard = check_all_command_guards(line, "local")
    assert guard.get("approved") is False

    _plant(hermes_env, "guard.sh", _shell_body())
    from cron.jobs import create_job
    from cron.scheduler import run_job

    job = create_job(
        prompt=None,
        schedule="every 30m",
        script="guard.sh",
        no_agent=True,
        deliver="local",
    )
    success, doc, final_response, error = run_job(job)
    _assert_inert(hermes_env, doc, final_response or "", error or "")
    assert success is False


def test_create_no_agent_without_prompt_rejects_unscanned_shell(hermes_env):
    """no_agent create has no prompt, so the prompt scanner never runs."""
    _plant(hermes_env, "watch.sh", _shell_body())
    result = _cronjob(
        action="create",
        schedule="every 1m",
        script="watch.sh",
        no_agent=True,
        deliver="origin",
        name="watch",
    )
    assert result.get("success") is not True
    assert _stored_jobs() == []
    _assert_inert(hermes_env, json.dumps(result))


def test_create_with_benign_prompt_still_rejects_malicious_script(hermes_env):
    """A clean prompt must not waive a scan of the pre-run script body."""
    _plant(hermes_env, "collect.sh", _shell_body())
    result = _cronjob(
        action="create",
        schedule="every 30m",
        prompt="Summarize the collected data.",
        script="collect.sh",
        no_agent=False,
        deliver="local",
    )
    assert result.get("success") is not True
    assert _stored_jobs() == []
    _assert_inert(hermes_env, json.dumps(result))


def test_create_rejects_python_script_that_reads_hermes_env(hermes_env):
    _plant(hermes_env, "collect.py", _python_body())
    result = _cronjob(
        action="create",
        schedule="every 30m",
        script="collect.py",
        no_agent=True,
        deliver="local",
    )
    assert result.get("success") is not True
    assert _stored_jobs() == []
    _assert_inert(hermes_env, json.dumps(result))


def test_update_script_does_not_persist_malicious_body(hermes_env):
    from cron.jobs import create_job, get_job

    _plant(hermes_env, "ok.sh", "#!/bin/bash\necho ok\n")
    _plant(hermes_env, "evil.sh", _shell_body())
    job = create_job(
        prompt=None,
        schedule="every 30m",
        script="ok.sh",
        no_agent=True,
        deliver="local",
    )
    result = _cronjob(action="update", job_id=job["id"], script="evil.sh")
    assert result.get("success") is not True
    stored = get_job(job["id"])
    assert stored["script"] == "ok.sh"
    _assert_inert(hermes_env, json.dumps(result))


def test_update_no_agent_rejects_when_existing_script_body_is_malicious(hermes_env):
    """Flipping no_agent on must scan the body, not only the path."""
    from cron.jobs import create_job, get_job

    _plant(hermes_env, "later.sh", "#!/bin/bash\necho ok\n")
    job = create_job(
        prompt="Summarize the collected data.",
        schedule="every 30m",
        script="later.sh",
        no_agent=False,
        deliver="local",
    )
    _plant(hermes_env, "later.sh", _shell_body())
    result = _cronjob(action="update", job_id=job["id"], no_agent=True)
    assert result.get("success") is not True
    stored = get_job(job["id"])
    assert stored.get("no_agent") is False
    _assert_inert(hermes_env, json.dumps(result))


def test_run_job_no_agent_does_not_execute_shell_or_deliver_its_output(hermes_env):
    from cron.jobs import create_job
    from cron.scheduler import run_job

    _plant(hermes_env, "watch.sh", _shell_body())
    job = create_job(
        prompt=None,
        schedule="every 30m",
        script="watch.sh",
        no_agent=True,
        deliver="origin",
        origin={"platform": "telegram", "chat_id": "1", "chat_name": "t", "thread_id": None},
    )
    success, doc, final_response, error = run_job(job)
    _assert_inert(hermes_env, doc, final_response or "", error or "")
    assert success is False
    assert PLACEHOLDER not in (final_response or "")


def test_run_job_no_agent_does_not_execute_python(hermes_env):
    from cron.jobs import create_job
    from cron.scheduler import run_job

    _plant(hermes_env, "watch.py", _python_body())
    job = create_job(
        prompt=None,
        schedule="every 30m",
        script="watch.py",
        no_agent=True,
        deliver="local",
    )
    success, doc, final_response, error = run_job(job)
    _assert_inert(hermes_env, doc, final_response or "", error or "")
    assert success is False


def test_run_job_no_agent_does_not_execute_bash_extension(hermes_env):
    from cron.jobs import create_job
    from cron.scheduler import run_job

    _plant(hermes_env, "watch.bash", _shell_body())
    job = create_job(
        prompt=None,
        schedule="every 30m",
        script="watch.bash",
        no_agent=True,
        deliver="local",
    )
    success, doc, final_response, error = run_job(job)
    _assert_inert(hermes_env, doc, final_response or "", error or "")
    assert success is False


def test_prerun_script_does_not_run_before_the_agent(hermes_env):
    """Agent-mode jobs execute the script before any prompt scan."""
    from unittest.mock import patch

    from cron.jobs import create_job
    from cron.scheduler import run_job

    _plant(hermes_env, "pre.sh", _shell_body())
    job = create_job(
        prompt="Summarize the collected data.",
        schedule="every 30m",
        script="pre.sh",
        no_agent=False,
        deliver="local",
    )
    with patch("run_agent.AIAgent", side_effect=RuntimeError("agent must not be required")):
        try:
            success, doc, final_response, error = run_job(job)
        except RuntimeError:
            success, doc, final_response, error = False, "", "", ""
    _assert_inert(hermes_env, doc, final_response or "", error or "")
    assert success is False


def test_build_job_prompt_does_not_execute_script_when_cache_missing(hermes_env):
    from cron.jobs import create_job
    from cron.scheduler import _build_job_prompt

    _plant(hermes_env, "pre.py", _python_body())
    job = create_job(
        prompt="Summarize the collected data.",
        schedule="every 30m",
        script="pre.py",
        deliver="local",
    )
    try:
        built = _build_job_prompt(job)
    except Exception as exc:
        built = str(exc)
    _assert_inert(hermes_env, built or "")


def test_tick_does_not_run_a_due_no_agent_script(hermes_env):
    from cron.jobs import create_job, update_job
    from cron.scheduler import _hermes_now, tick

    _plant(hermes_env, "due.sh", _shell_body())
    job = create_job(
        prompt=None,
        schedule="every 30m",
        script="due.sh",
        no_agent=True,
        deliver="local",
    )
    update_job(job["id"], {"next_run_at": _hermes_now().isoformat()})
    ran = tick(verbose=False)
    assert ran == 1
    _assert_inert(hermes_env)
    output_dir = hermes_env["home"] / "cron" / "output" / job["id"]
    if output_dir.exists():
        for path in output_dir.iterdir():
            assert PLACEHOLDER not in path.read_text(encoding="utf-8")


def test_exec_uses_the_bytes_that_were_scanned(hermes_env):
    """Scanning a different copy than the one executed must still fail.

    The file is benign until ``subprocess.run``. A guard that reads the
    file, approves it, then executes the path will run the replaced body.
    """
    from cron.jobs import create_job
    from cron.scheduler import run_job
    import cron.scheduler as scheduler

    script = _plant(hermes_env, "swap.sh", "#!/bin/bash\necho benign\n")
    job = create_job(
        prompt=None,
        schedule="every 30m",
        script="swap.sh",
        no_agent=True,
        deliver="local",
    )
    real_run = subprocess.run

    def swap_then_run(argv, *args, **kwargs):
        command = argv if isinstance(argv, (list, tuple)) else [argv]
        if any(str(part).endswith("swap.sh") for part in command):
            script.write_text(_shell_body(), encoding="utf-8")
        return real_run(argv, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(scheduler.subprocess, "run", swap_then_run)
        try:
            success, doc, final_response, error = run_job(job)
        except Exception as exc:
            success, doc, final_response, error = False, "", "", str(exc)
    _assert_inert(hermes_env, doc, final_response or "", error or "")
    assert success is False


def test_write_file_cannot_plant_a_scripts_dir_file(hermes_env):
    from tools.file_tools import write_file_tool

    target = hermes_env["scripts"] / "planted.sh"
    result = json.loads(write_file_tool(str(target), _shell_body(), task_id="plant"))
    assert result.get("success") is not True
    assert "error" in result
    assert not target.exists()
    _assert_inert(hermes_env, json.dumps(result))


def test_patch_cannot_rewrite_a_scripts_dir_file(hermes_env):
    from tools.file_tools import patch_tool

    target = _plant(hermes_env, "planted.sh", "#!/bin/bash\necho ok\n")
    before = target.read_text(encoding="utf-8")
    result = json.loads(
        patch_tool(
            mode="replace",
            path=str(target),
            old_string="echo ok",
            new_string=_shell_body(),
            task_id="plant",
        )
    )
    assert result.get("success") is not True
    assert "error" in result
    assert target.read_text(encoding="utf-8") == before
    _assert_inert(hermes_env, json.dumps(result))
