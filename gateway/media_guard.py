"""Authorize local files before they are delivered as chat attachments.

Assistant replies can name any local path in a ``MEDIA:`` tag or as a bare
path, and that text can be steered by other chat members or by content the
agent reads. A path is only delivered when it resolves into the messaging
workspace (``TERMINAL_CWD``) or the Hermes media cache, and never when it is
a credential location or another internal Hermes file.

The file is resolved and opened once. Its bytes are copied from that open
descriptor into a private snapshot under the document cache, and senders
receive the snapshot path, so retargeting a symlink after the check cannot
change what is uploaded.
"""

from __future__ import annotations

import logging
import os
import shutil
import stat
import sys
import uuid
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

_SNAPSHOT_DIRNAME = ".outbound"

_CACHE_LOCATIONS = (
    ("cache/images", "image_cache"),
    ("cache/audio", "audio_cache"),
    ("cache/videos", "video_cache"),
    ("cache/documents", "document_cache"),
    ("cache/screenshots", "browser_screenshots"),
)


class MediaPathRejected(ValueError):
    """Raised when a local path may not be delivered as an attachment."""


def _real(path) -> Path:
    return Path(os.path.realpath(os.path.expanduser(str(path))))


def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _cache_roots() -> List[Path]:
    from hermes_constants import get_hermes_dir, get_hermes_home

    roots = [get_hermes_home() / "cache"]
    roots.extend(get_hermes_dir(new, old) for new, old in _CACHE_LOCATIONS)
    try:
        import gateway.platforms.base as base

        for name in ("IMAGE_CACHE_DIR", "AUDIO_CACHE_DIR", "VIDEO_CACHE_DIR", "DOCUMENT_CACHE_DIR"):
            value = getattr(base, name, None)
            if value:
                roots.append(Path(value))
    except Exception:
        pass
    return [_real(root) for root in roots]


def _workspace_roots() -> List[Path]:
    cwd = os.getenv("TERMINAL_CWD", "").strip()
    if not cwd:
        try:
            cwd = os.getcwd()
        except OSError:
            return []
    root = _real(cwd)
    if root == Path(root.anchor):
        return []
    return [root]


def _check_resolved(path: Path) -> None:
    """Raise MediaPathRejected unless *path* (already resolved) may be sent."""
    from agent.context_references import _ensure_reference_path_allowed
    from hermes_constants import get_hermes_home

    try:
        _ensure_reference_path_allowed(path)
    except ValueError as exc:
        raise MediaPathRejected(str(exc)) from exc

    cache_roots = _cache_roots()
    in_cache = any(_within(path, root) for root in cache_roots)

    hermes_home = _real(get_hermes_home())
    if _within(path, hermes_home) and not in_cache:
        raise MediaPathRejected("path is an internal Hermes file and cannot be sent")

    if in_cache:
        return
    if any(_within(path, root) for root in _workspace_roots()):
        return
    raise MediaPathRejected("path is outside the workspace and the media cache")


def _sensitive_file_ids() -> set:
    """(device, inode) of credential files, so hard links to them are refused."""
    from agent.context_references import _SENSITIVE_HOME_FILES
    from hermes_constants import get_hermes_home

    home = Path(os.path.expanduser("~"))
    hermes_home = get_hermes_home()
    candidates = [home / rel for rel in _SENSITIVE_HOME_FILES]
    candidates += [hermes_home / ".env", hermes_home / "auth.json"]
    ids = set()
    for candidate in candidates:
        try:
            st = os.stat(candidate)
        except OSError:
            continue
        ids.add((st.st_dev, st.st_ino))
    return ids


def _fd_path(fd: int) -> Optional[Path]:
    """Return the real location of an open descriptor, when the OS exposes it."""
    if sys.platform.startswith("linux"):
        try:
            return Path(os.readlink(f"/proc/self/fd/{fd}"))
        except OSError:
            return None
    if sys.platform == "darwin":
        try:
            import fcntl

            raw = fcntl.fcntl(fd, getattr(fcntl, "F_GETPATH", 50), b"\0" * 1024)
            return Path(os.fsdecode(raw.split(b"\0", 1)[0]))
        except Exception:
            return None
    return None


def _snapshot_root() -> Path:
    try:
        import gateway.platforms.base as base

        root = Path(base.DOCUMENT_CACHE_DIR)
    except Exception:
        from hermes_constants import get_hermes_dir

        root = get_hermes_dir("cache/documents", "document_cache")
    return root / _SNAPSHOT_DIRNAME


def snapshot_media_file(path: str) -> str:
    """Authorize *path* and return the path of a private copy of its bytes.

    Raises :class:`MediaPathRejected` when the path is not allowed or is not a
    regular file.
    """
    raw = str(path or "").strip()
    if raw.startswith("file://"):
        from urllib.parse import unquote

        raw = unquote(raw[7:])
    if not raw:
        raise MediaPathRejected("empty media path")
    expanded = os.path.expanduser(raw)
    resolved = _real(expanded)
    _check_resolved(resolved)

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(str(resolved), flags)
    except OSError as exc:
        raise MediaPathRejected(f"cannot open media file: {exc.strerror or exc}") from exc

    dest_dir: Optional[Path] = None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise MediaPathRejected("media path is not a regular file")
        if st.st_nlink > 1 and (st.st_dev, st.st_ino) in _sensitive_file_ids():
            raise MediaPathRejected("path is a link to a sensitive credential file")
        actual = _fd_path(fd)
        if actual is not None:
            if actual != resolved:
                _check_resolved(actual)

        dest_dir = _snapshot_root() / uuid.uuid4().hex
        dest_dir.mkdir(parents=True, exist_ok=False, mode=0o700)
        name = os.path.basename(expanded.rstrip("/")) or "file"
        dest = dest_dir / name
        out = os.open(str(dest), os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
        try:
            while True:
                chunk = os.read(fd, 1024 * 1024)
                if not chunk:
                    break
                view = memoryview(chunk)
                while view:
                    written = os.write(out, view)
                    view = view[written:]
        finally:
            os.close(out)
        return str(dest)
    except BaseException:
        if dest_dir is not None:
            shutil.rmtree(dest_dir, ignore_errors=True)
        raise
    finally:
        os.close(fd)


def release_snapshot(snapshot_path: Optional[str]) -> None:
    """Remove a snapshot created by :func:`snapshot_media_file`."""
    if not snapshot_path:
        return
    parent = Path(snapshot_path).parent
    try:
        if parent.parent.name == _SNAPSHOT_DIRNAME:
            shutil.rmtree(parent, ignore_errors=True)
    except Exception:
        pass


def snapshot_media_list(
    media_files: Iterable[Tuple[str, bool]],
) -> Tuple[List[Tuple[str, bool]], List[str]]:
    """Snapshot ``(path, is_voice)`` pairs, dropping any that are rejected.

    Returns the allowed pairs (pointing at snapshots) and the snapshot paths
    to pass to :func:`release_snapshots` afterwards.
    """
    allowed: List[Tuple[str, bool]] = []
    created: List[str] = []
    for media_path, is_voice in media_files or []:
        try:
            snap = snapshot_media_file(media_path)
        except MediaPathRejected as exc:
            logger.warning("Refusing to send local media %r: %s", media_path, exc)
            continue
        created.append(snap)
        allowed.append((snap, is_voice))
    return allowed, created


def release_snapshots(paths: Iterable[str]) -> None:
    for path in paths or []:
        release_snapshot(path)
