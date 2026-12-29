"""Host-scoped, approval-required UTF-8 file reads on supported POSIX systems."""
import os
import re
import stat
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Iterator

from agent.core import Tool
from agent.permissions import PermissionDeniedError, ToolPermission


DEFAULT_MAX_BYTES = 64 * 1024
_MAX_BYTES = 1024 * 1024
_MAX_FILES = 128
_MAX_DEPTH = 16
_MAX_PATH = 512
_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


class FileReadError(RuntimeError):
    """A scoped file could not be safely read; no local path is disclosed."""


def _supported() -> bool:
    return (
        os.name == "posix"
        and all(hasattr(os, flag) for flag in ("O_DIRECTORY", "O_NOFOLLOW", "O_NONBLOCK"))
        and os.open in os.supports_dir_fd
        and os.stat in os.supports_dir_fd
        and os.stat in os.supports_follow_symlinks
    )


def _parts(path: str) -> tuple[str, ...]:
    if type(path) is not str or not 1 <= len(path) <= _MAX_PATH:
        raise ValueError("Invalid relative file path")
    parts = tuple(path.split("/"))
    if len(parts) > _MAX_DEPTH or not all(_COMPONENT.fullmatch(p) for p in parts):
        raise ValueError("Invalid relative file path")
    return parts


def _check_regular(info: os.stat_result, device: int, max_bytes: int) -> None:
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_dev != device:
        raise PermissionDeniedError("File is not an eligible regular file")
    if info.st_size > max_bytes:
        raise FileReadError("File exceeds byte limit")


def _identity(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _read(root_fd: int, device: int, parts: tuple[str, ...], max_bytes: int) -> str:
    """Walk only by directory descriptors and refuse symlinks at every step."""
    with ExitStack() as opened:
        current = root_fd
        for part in parts[:-1]:
            current = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=current)
            opened.callback(os.close, current)
            if os.fstat(current).st_dev != device:
                raise PermissionDeniedError("Cross-device path denied")
        # Check before opening to avoid opening known special files. Check the
        # opened descriptor again, so a substituted entry is not accepted.
        before = os.stat(parts[-1], dir_fd=current, follow_symlinks=False)
        _check_regular(before, device, max_bytes)
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=current)
        opened.callback(os.close, fd)
        initial = os.fstat(fd)
        _check_regular(initial, device, max_bytes)
        if _identity(before) != _identity(initial):
            raise FileReadError("File changed while opening")

        data = bytearray()
        while len(data) <= max_bytes:
            block = os.read(fd, min(DEFAULT_MAX_BYTES, max_bytes + 1 - len(data)))
            if not block:
                break
            data.extend(block)
        if len(data) > max_bytes:
            raise FileReadError("File exceeds byte limit")
        final = os.fstat(fd)
        _check_regular(final, device, max_bytes)
        if _identity(initial) != _identity(final) or len(data) != initial.st_size:
            raise FileReadError("File changed while reading")
        try:
            return data.decode("utf-8", errors="strict")
        except UnicodeError:
            raise FileReadError("File is not valid UTF-8") from None


@contextmanager
def restricted_file_tool(
    root: str | Path,
    allowed_paths: tuple[str, ...],
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> Iterator[Tool]:
    """Yield a scoped tool; register it only for the lifetime of this context.

    The trusted host must select a dedicated local directory containing only
    nonconfidential inputs, with no untrusted local writers or mount changes.
    The model controls only the exact relative path in a proposed action.
    """
    if type(allowed_paths) is not tuple or not 1 <= len(allowed_paths) <= _MAX_FILES:
        raise ValueError("Provide an immutable tuple of 1 to 128 allowed paths")
    allowed = frozenset(_parts(path) for path in allowed_paths)
    if len(allowed) != len(allowed_paths):
        raise ValueError("Duplicate allowed paths")
    if type(max_bytes) is not int or not 1 <= max_bytes <= _MAX_BYTES:
        raise ValueError("max_bytes must be an integer from 1 to 1048576")
    directory = Path(root)
    if not directory.is_absolute() or directory == Path(directory.anchor):
        raise ValueError("Provide an absolute, non-root input directory")
    if not _supported():
        raise FileReadError("Secure directory-relative opens are unavailable")

    try:
        root_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError:
        raise FileReadError("Input directory cannot be opened safely") from None
    active = True
    try:
        device = os.fstat(root_fd).st_dev

        def execute(path: str) -> str:
            if not active:
                raise FileReadError("File scope is closed")
            try:
                parts = _parts(path)
            except ValueError:
                raise PermissionDeniedError("Path is not allowed") from None
            if parts not in allowed:
                raise PermissionDeniedError("Path is not allowed")
            try:
                return _read(root_fd, device, parts, max_bytes)
            except PermissionDeniedError:
                raise
            except OSError:
                raise FileReadError("File cannot be read safely") from None

        # Reading is nondestructive, but exposing file content needs approval.
        # The registry checks this exact request before the callback is invoked.
        yield Tool("read_scoped_text", execute, ToolPermission.APPROVAL_REQUIRED)
    finally:
        active = False
        os.close(root_fd)
