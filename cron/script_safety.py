"""Safety checks for scripts run by cron jobs.

Scheduled scripts execute with no human in the loop, so their bodies get
the same dangerous-command checks the terminal tool applies to a single
command line, plus the cron prompt threat scan, plus checks for Python
code that reads credential files or deletes trees.
"""

from __future__ import annotations

import re
from typing import Optional

MAX_SCRIPT_BYTES = 1024 * 1024

_SCRIPT_THREAT_PATTERNS = [
    (r'(?<![\w.])\.env\b', "references a .env credentials file"),
    (r'\.(?:netrc|pgpass|npmrc|pypirc)\b', "references a credentials file"),
    (r'authorized_keys|\.ssh[/\\\'"]', "references SSH keys"),
    (r'\bauth\.json\b', "references the Hermes auth store"),
    (r'\bshutil\s*\.\s*rmtree\b', "recursive delete (shutil.rmtree)"),
]
_SCRIPT_THREAT_COMPILED = [
    (re.compile(p, re.IGNORECASE), desc) for p, desc in _SCRIPT_THREAT_PATTERNS
]


def decode_script(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


def scan_script_body(body: str) -> Optional[str]:
    """Return a reason string when the script body must not run, else None."""
    from tools.approval import (
        _normalize_command_for_detection,
        detect_dangerous_command,
        detect_hardline_command,
    )
    from tools.cronjob_tools import _scan_cron_prompt

    if "\x00" in body:
        return "script contains NUL bytes"

    is_hardline, desc = detect_hardline_command(body)
    if is_hardline:
        return f"script contains a blocked command ({desc})"

    is_dangerous, _key, desc = detect_dangerous_command(body)
    if is_dangerous:
        return f"script contains a command that requires approval ({desc})"

    prompt_error = _scan_cron_prompt(body)
    if prompt_error:
        return f"script {prompt_error[0].lower()}{prompt_error[1:]}"

    normalized = _normalize_command_for_detection(body)
    for pattern_re, desc in _SCRIPT_THREAT_COMPILED:
        if pattern_re.search(normalized):
            return f"script {desc}"
    return None


def scan_script_bytes(data: bytes) -> Optional[str]:
    if len(data) > MAX_SCRIPT_BYTES:
        return f"script is larger than {MAX_SCRIPT_BYTES} bytes"
    return scan_script_body(decode_script(data))
