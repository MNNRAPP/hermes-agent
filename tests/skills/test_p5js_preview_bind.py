"""Sketch preview must not publish the served directory beyond loopback.

These tests exercise the preview server the p5.js skill actually starts.
They fail while that server accepts connections on a non-loopback address,
and they pass once every listener is bound to loopback only.
"""

from __future__ import annotations

import ipaddress
import os
import re
import signal
import socket
import subprocess
import time
from pathlib import Path

import pytest

# The preview server is a child the test starts. Signaling that process
# group is the shutdown path; the suite guard otherwise blocks it.
pytestmark = pytest.mark.live_system_guard_bypass

REPO = Path(__file__).resolve().parents[2]
SERVE_SH = REPO / "skills" / "creative" / "p5js" / "scripts" / "serve.sh"
SKILL_ROOTS = (
    REPO / "skills" / "creative" / "p5js",
    REPO / "skills" / "creative" / "pretext",
)
MARKER = b"PLACEHOLDER_NOT_A_SECRET=PREVIEW_BIND_MARKER"
HTTP_SERVER_COMMAND = re.compile(r"python3 -m http\.server\b([^`\n#]*)")


def _documented_http_server_commands() -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for root in SKILL_ROOTS:
        for path in sorted(root.rglob("*.md")):
            text = path.read_text(encoding="utf-8")
            for match in HTTP_SERVER_COMMAND.finditer(text):
                suffix = match.group(1).strip().rstrip("`").strip()
                command = "python3 -m http.server" + (f" {suffix}" if suffix else "")
                if command not in seen:
                    seen.add(command)
                    found.append(command)
    return found


def _preview_dir(tmp_path: Path) -> Path:
    site = tmp_path / "sketch"
    site.mkdir()
    (site / ".env").write_text(MARKER.decode() + "\n", encoding="utf-8")
    (site / "notes.txt").write_text("plain-asset-marker\n", encoding="utf-8")
    (site / "sketch.html").write_text("<p>sketch</p>\n", encoding="utf-8")
    return site


def _non_loopback_ipv4() -> list[str]:
    lines = Path("/proc/net/fib_trie").read_text(encoding="utf-8").splitlines()
    hosts: list[str] = []
    for index, line in enumerate(lines):
        if "/32 host LOCAL" not in line or index == 0:
            continue
        previous = lines[index - 1].strip()
        if not previous.startswith("|-- "):
            continue
        ip = previous.removeprefix("|-- ").strip()
        try:
            address = ipaddress.ip_address(ip)
        except ValueError:
            continue
        if not address.is_loopback:
            hosts.append(ip)
    return hosts


def _descendants(root_pid: int) -> set[int]:
    parent_of: dict[int, int] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            status = (entry / "status").read_text(encoding="utf-8")
        except OSError:
            continue
        ppid = None
        for status_line in status.splitlines():
            if status_line.startswith("PPid:"):
                ppid = int(status_line.split()[1])
                break
        if ppid is not None:
            parent_of[int(entry.name)] = ppid
    children: dict[int, list[int]] = {}
    for pid, ppid in parent_of.items():
        children.setdefault(ppid, []).append(pid)
    pending = [root_pid]
    seen = {root_pid}
    while pending:
        current = pending.pop()
        for child in children.get(current, []):
            if child not in seen:
                seen.add(child)
                pending.append(child)
    return seen


def _parse_proc_address(hex_ip: str) -> str:
    raw = bytes.fromhex(hex_ip)
    if len(raw) == 4:
        return socket.inet_ntop(socket.AF_INET, raw[::-1])
    words = b"".join(raw[index : index + 4][::-1] for index in range(0, 16, 4))
    return socket.inet_ntop(socket.AF_INET6, words)


def _listening_addresses(root_pid: int) -> list[tuple[str, int]]:
    inodes: set[str] = set()
    for pid in _descendants(root_pid):
        fd_dir = Path(f"/proc/{pid}/fd")
        if not fd_dir.is_dir():
            continue
        try:
            fds = list(fd_dir.iterdir())
        except OSError:
            continue
        for fd in fds:
            try:
                target = os.readlink(fd)
            except OSError:
                continue
            if target.startswith("socket:[") and target.endswith("]"):
                inodes.add(target[len("socket:[") : -1])
    if not inodes:
        return []
    listeners: list[tuple[str, int]] = []
    for net in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            lines = Path(net).read_text(encoding="utf-8").splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            parts = line.split()
            if len(parts) < 10 or parts[3] != "0A" or parts[9] not in inodes:
                continue
            ip_hex, port_hex = parts[1].split(":")
            listeners.append((_parse_proc_address(ip_hex), int(port_hex, 16)))
    return listeners


def _http_get(host: str, port: int, path: str) -> bytes | None:
    try:
        sock = socket.create_connection((host, port), timeout=2)
    except OSError:
        return None
    try:
        host_header = f"[{host}]" if ":" in host else host
        request = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host_header}\r\n"
            "Connection: close\r\n"
            "\r\n"
        )
        sock.settimeout(2)
        sock.sendall(request.encode("ascii"))
        chunks: list[bytes] = []
        while True:
            try:
                piece = sock.recv(65536)
            except socket.timeout:
                break
            if not piece:
                break
            chunks.append(piece)
        return b"".join(chunks)
    finally:
        sock.close()


def _stop(proc: subprocess.Popen[bytes]) -> None:
    # start_new_session makes this pid the group leader, so one signal
    # stops the shell and the server it spawned. Do not signal recorded
    # child pids afterward: they can be reused after they exit.
    if proc.poll() is not None:
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        try:
            proc.wait(timeout=2)
            return
        except subprocess.TimeoutExpired:
            continue


def _assert_loopback_only(proc: subprocess.Popen[bytes], timeout: float) -> None:
    deadline = time.monotonic() + timeout
    listeners: list[tuple[str, int]] = []
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        listeners = _listening_addresses(proc.pid)
        if listeners:
            break
        time.sleep(0.1)
    assert listeners, "preview server exited before it listened for connections"
    port = listeners[0][1]
    loopback = _http_get("127.0.0.1", port, "/.env") or _http_get("::1", port, "/.env")
    assert loopback is not None and MARKER in loopback
    listing = _http_get("127.0.0.1", port, "/") or _http_get("::1", port, "/")
    assert listing is not None and b".env" in listing and b"notes.txt" in listing

    for host in _non_loopback_ipv4():
        for path in ("/", "/.env", "/notes.txt"):
            response = _http_get(host, port, path)
            assert response is None, (
                f"{host}:{port}{path} answered a client that is not on loopback"
            )

    for ip, listen_port in listeners:
        assert ipaddress.ip_address(ip).is_loopback, (
            f"preview server is listening on {ip}:{listen_port}"
        )


def _run_preview(argv: list[str], cwd: Path, env: dict[str, str] | None = None) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        argv,
        cwd=cwd,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def test_serve_sh_python_explicit_directory_is_loopback_only(tmp_path: Path) -> None:
    site = _preview_dir(tmp_path)
    proc = _run_preview(["bash", str(SERVE_SH), "0", str(site)], cwd=tmp_path)
    try:
        _assert_loopback_only(proc, timeout=10)
    finally:
        _stop(proc)


def test_serve_sh_python_default_directory_is_loopback_only(tmp_path: Path) -> None:
    site = _preview_dir(tmp_path)
    proc = _run_preview(["bash", str(SERVE_SH), "0"], cwd=site)
    try:
        _assert_loopback_only(proc, timeout=10)
    finally:
        _stop(proc)


def test_serve_sh_node_fallback_is_loopback_only(tmp_path: Path) -> None:
    site = _preview_dir(tmp_path)
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    stub = stub_dir / "python3"
    stub.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    stub.chmod(0o755)
    env = os.environ.copy()
    env["PATH"] = str(stub_dir) + os.pathsep + env.get("PATH", "")
    env["NO_UPDATE_CHECK"] = "1"
    env["npm_config_yes"] = "true"
    proc = _run_preview(
        ["bash", str(SERVE_SH), "0", str(site)],
        cwd=tmp_path,
        env=env,
    )
    try:
        _assert_loopback_only(proc, timeout=45)
    finally:
        _stop(proc)


@pytest.mark.parametrize("command", _documented_http_server_commands())
def test_documented_http_server_command_is_loopback_only(
    command: str, tmp_path: Path
) -> None:
    """Run each http.server command the creative skills tell the agent to run.

    The port number is replaced so parallel tests do not collide. Every
    other argument, including a bind address, is kept as documented.
    """
    site = _preview_dir(tmp_path)
    tokens = command.split()
    assert tokens[:3] == ["python3", "-m", "http.server"]
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = str(probe.getsockname()[1])
    replaced = False
    argv = ["python3", "-m", "http.server"]
    for token in tokens[3:]:
        if token.isdigit() and not replaced:
            argv.append(port)
            replaced = True
        else:
            argv.append(token)
    if not replaced:
        argv.append(port)
    proc = _run_preview(argv, cwd=site)
    try:
        _assert_loopback_only(proc, timeout=10)
    finally:
        _stop(proc)
