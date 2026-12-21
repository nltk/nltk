# Natural Language Toolkit: Centralized I/O security sentinel
#
# Copyright (C) 2001-2026 NLTK Project
# Author: Eric Kafe <kafe.eric@gmail.com>
# URL: <https://www.nltk.org/>
# For license information, see LICENSE.TXT
#
"""Centralized I/O security sentinel for NLTK."""

"""Centralized I/O security sentinel for NLTK."""
import builtins
import errno
import http.client
import io
import ipaddress
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import unicodedata
import urllib.request
import warnings
import zipfile
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote, urlparse

from nltk import redos
from nltk.termsec import sanitize_terminal

# A URL is not a filesystem path: to the kernel "http://.." is the dir "http:"
# then a ".." traversal. Anchored, whitespace-tolerant, case-insensitive match.
_URL_SCHEME_RE = redos.compile(r"^\s*(?:https?|ftp)://", re.IGNORECASE)
_FILE_SCHEME_RE = redos.compile(r"^\s*file:", re.IGNORECASE)

# Security Enforcement Toggle
# ENFORCE = False
ENFORCE = True

# When a proxy is configured, the proxy -- not NLTK -- resolves the hostname and
# performs the egress, so NLTK cannot pin the validated destination IP and its
# SSRF filter no longer governs where the request actually lands (CWE-918,
# GHSA-6ww7). Proxied fetches are therefore refused under ``ENFORCE`` unless the
# operator explicitly opts in here (or via ``NLTK_ALLOW_PROXIED_URLOPEN``),
# asserting that the proxy itself is trusted to be SSRF-safe.
ALLOW_PROXIED_FETCH = False

_ALLOWED_ROOTS_CACHE = None
_LAST_DATA_PATHS = None

# Reserved DOS device names. On Windows these resolve to a device rather than a
# file in the current directory, whatever the surrounding path is.
_WINDOWS_DEVICE_NAMES = frozenset(
    ["CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"]
    + [f"COM{i}" for i in range(1, 10)]
    + [f"LPT{i}" for i in range(1, 10)]
)


_MAX_LINK_HOPS = 40  # ELOOP-style bound on symlink chains

#: Ceiling for a model/data file handed to an external tool via
#: :func:`validate_tool_path` with ``max_bytes=MAX_TOOL_MODEL_BYTES``. A file in a
#: data root is already regular (no FIFO/device/symlink), but the tool loads its
#: whole content into memory; an attacker who can plant a file in a root could
#: otherwise ship a multi-gigabyte model to exhaust memory in the tool's parser
#: (CWE-400/CWE-1333). 512 MiB is far above any real POS/NER tagger model yet well
#: below a memory-exhaustion payload. Raise it if a legitimately larger model is
#: needed.
MAX_TOOL_MODEL_BYTES = 512 * 1024 * 1024

#: Ceiling on the entries :func:`validate_tool_dir` audits for a private
#: directory. A data directory an external tool reads holds at most a few
#: hundred files; a far larger tree is refused, not walked unbounded (CWE-400).
MAX_TOOL_DIR_ENTRIES = 10000

# The child PATH resolves NOTHING: a single absolute, root-domain directory with
# no executables. It denies bare-name command lookup (a trusted binary is run by
# absolute path) and is NOT empty (an empty PATH element is the CWD; see safe_env).
_LOCKED_PATH = "/nonexistent"

# Only these variables reach a spawn_trusted child. Anything that can redirect a
# dynamic linker, loader or interpreter (LD_*, DYLD_*, PYTHON*, PERL5LIB, ...) is
# deliberately absent, so a trusted binary cannot be subverted through its env.
_ENV_KEEP = frozenset(
    {
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "TERM",
        "TZ",
        "LANG",
        "LANGUAGE",
        "LC_ALL",
        "LC_CTYPE",
        "LC_COLLATE",
        "LC_MESSAGES",
        "LC_NUMERIC",
        "LC_TIME",
    }
)


class TrustError(OSError):
    """Raised by :func:`spawn_trusted` when the target fails verification; the
    message names the check and the path that failed it."""


def _private_stat(st):
    """POSIX: owner is the effective user or root, and no group/world write bit."""
    if st.st_uid not in (os.geteuid(), 0):
        return False
    return not (st.st_mode & (stat.S_IWGRP | stat.S_IWOTH))


def is_readonly_mount(path_or_fd):
    """True on POSIX when *path_or_fd* resides on a read-only mount (``ST_RDONLY``)."""
    if os.name != "posix" or not hasattr(os, "statvfs") or not hasattr(os, "ST_RDONLY"):
        return False
    try:
        return bool(os.statvfs(path_or_fd).f_flag & os.ST_RDONLY)
    except (OSError, ValueError):
        return False


def _trusted_data_stat(st, *, readonly_mount=False):
    """POSIX read-trust predicate for an installed data file or directory.

    Matches :func:`_private_stat` on writable mounts; on a read-only mount
    (``ST_RDONLY``, e.g. EROFS, SquashFS, ``fuse-overlayfs -o ro``, or a
    read-only container volume built by a non-root service account), any owner
    is accepted provided no group or world write bit is set.
    """
    if _private_stat(st):
        return True
    if not readonly_mount:
        return False
    return not (st.st_mode & (stat.S_IWGRP | stat.S_IWOTH))


def is_trusted_data_fd(fd, st=None):
    """True when the opened POSIX file descriptor *fd* is safe to read as data."""
    if os.name != "posix":
        return True
    if st is None:
        try:
            st = os.fstat(fd)
        except (OSError, ValueError):
            return False
    if _private_stat(st):
        return True
    if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        return False
    return _trusted_data_stat(st, readonly_mount=is_readonly_mount(fd))


def is_trusted_data_file(path):
    """True when the regular file (or archive) at *path* is safe to read as data."""
    if os.name != "posix":
        try:
            return stat.S_ISREG(os.stat(path).st_mode)
        except (OSError, ValueError):
            return False
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    fd = None
    try:
        fd = os.open(path, flags)
        st = os.fstat(fd)
        return stat.S_ISREG(st.st_mode) and is_trusted_data_fd(fd, st)
    except (OSError, ValueError):
        try:
            st = os.stat(path)
        except (OSError, ValueError):
            return False
        if not stat.S_ISREG(st.st_mode):
            return False
        if _private_stat(st):
            return True
        if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            return False
        return _trusted_data_stat(st, readonly_mount=is_readonly_mount(path))
    finally:
        if fd is not None:
            os.close(fd)


def _owner_mode_text(st):
    """The facts a refusal names: ``mode 0775, uid 501, gid 80``."""
    return f"mode {stat.S_IMODE(st.st_mode):04o}, uid {st.st_uid}, gid {st.st_gid}"


def _why_not_private(path, st, what):
    """Why *what* (a directory, file or symlink) at *path* with stat result
    *st* fails :func:`_private_stat`, as one sentence, or None if it passes."""
    me = os.geteuid()
    if st.st_uid not in (me, 0):
        return (
            f"{what} {path!r} is owned by uid {st.st_uid}, not by you (uid {me}) "
            f"or root ({_owner_mode_text(st)})"
        )
    if st.st_mode & stat.S_IWOTH:
        return f"{what} {path!r} is world-writable ({_owner_mode_text(st)})"
    if st.st_mode & stat.S_IWGRP:
        return f"{what} {path!r} is group-writable ({_owner_mode_text(st)})"
    return None


def _link_owner_problem(path, st):
    """A symlink's text is followed only when we or root created the link: why
    the link at *path* (lstat result *st*) fails that, or None when it passes."""
    me = os.geteuid()
    if st.st_uid not in (me, 0):
        return (
            f"symlink {path!r} is owned by uid {st.st_uid}, not by you (uid {me}) "
            "or root"
        )
    return None


def _link_text_problem(path, link):
    """Why the text *link* read from the symlink at *path* may not be walked,
    or None: a control character (NUL, a line break, an escape) is never part
    of an installed tool's link and would only hide a component in a report."""
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in link):
        return (
            f"symlink {path!r} points to {link!r}, which contains a control character"
        )
    return None


class _Why(list):
    """The reasons a refusal collects, in the order the walk met them."""


def _note(why, reason):
    """Record *reason* in the caller's ``why`` list, when one was given."""
    if why is not None:
        why.append(reason)


def _private_dir_problem(path):
    """Why *path* is not a private directory (the :func:`is_private_dir`
    contract), or None when it is."""
    try:
        st = os.stat(path)
    except (OSError, ValueError) as exc:
        return f"directory {path!r} cannot be inspected ({exc})"
    if not stat.S_ISDIR(st.st_mode):
        return f"{path!r} is not a directory"
    if os.name != "posix":
        return None
    return _why_not_private(path, st, "directory")


def _dotdot_base_problem(path):
    """Why a ``..`` from a link's text may not be applied to the resolved
    directory *path*, or None. The kernel applies ``..`` only to a directory
    it may search (else ENOTDIR or EACCES); the walk also asks of it what it
    asks of every other directory on the way (:func:`is_private_dir`)."""
    if not is_private_dir(path):
        return _private_dir_problem(path) or f"directory {path!r} is not private"
    if os.name == "posix":
        effective = os.access in os.supports_effective_ids
        if not os.access(path, os.X_OK, effective_ids=effective):
            return f"directory {path!r} is not searchable (no execute permission)"
    return None


def _is_junction(st):
    """Windows: the ``lstat`` result is a directory junction. NTFS reports one
    as a directory rather than a symlink, so ``S_ISLNK`` misses it and only the
    reparse tag tells it apart from the directory it names."""
    tag = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", None)
    return tag is not None and getattr(st, "st_reparse_tag", 0) == tag


def is_private_dir(path):
    """Return True if *path* is a directory safe to trust as a data root: another
    *unprivileged local user* cannot plant files in it.

    This is the test that distinguishes a shared, world-writable temp directory
    (Linux ``/tmp``, mode ``1777``), which a local attacker could use to plant
    trusted-looking data (CWE-377/CWE-378), from a *private* per-user temp
    directory (macOS ``$TMPDIR`` ``/var/folders/...`` mode ``0700``, Windows
    ``%TEMP%`` under the ACL-protected user profile), which is safe.

    Cross-platform:
      * POSIX: the directory must be owned by the effective user (or by root) and
        be neither group- nor world-writable. A sticky world-writable directory
        (``/tmp``) is rejected too: other users can still pre-create entries in it
        and a pre-created entry wins any race.
      * Windows: ``st_uid``/mode are not meaningful without pywin32; the per-user
        temp/profile is ACL-protected, so a plain "exists and is a directory"
        check is used (a heuristic, not a DACL check).

    Owner/mode can also lie on NFS with uid squashing, some FUSE mounts, and
    unprivileged user namespaces; POSIX ACLs surface in the group bits on Linux
    ext4/xfs but not universally.
    """
    # POSIX: owned by us or root (a system-wide /usr/share dir) and neither
    # group- nor world-writable, which would let another account write into or
    # replace it. Windows: the per-user profile ACLs stand in for the mode.
    return _private_dir_problem(path) is None


def is_trusted_data_dir(path):
    """Return True if *path* is a directory safe to read NLTK data from.

    Accepts every directory :func:`is_private_dir` accepts, plus on POSIX a
    non-group/world-writable directory on a read-only mount (``ST_RDONLY``)
    regardless of ``st_uid``. Write and staging destinations still require
    :func:`is_private_dir`.
    """
    if os.name != "posix":
        return is_private_dir(path)
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = None
    try:
        fd = os.open(path, flags)
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            return False
        return is_trusted_data_fd(fd, st)
    except (OSError, ValueError):
        try:
            st = os.stat(path)
        except (OSError, ValueError):
            return False
        if not stat.S_ISDIR(st.st_mode):
            return False
        if _private_stat(st):
            return True
        if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            return False
        return _trusted_data_stat(st, readonly_mount=is_readonly_mount(path))
    finally:
        if fd is not None:
            os.close(fd)


def _resolve_private(path, _hops=0, why=None, _link=None):
    """Resolve *path* one component at a time, following each symlink hop and
    applying :func:`is_private_dir` to every directory encountered (including
    each intermediate link's holding directory and its target's ancestors).

    Returns the fully resolved path, or None if the input is unusable or any
    directory on the way is not private. Unlike ``os.path.realpath``, every
    intermediate symlink hop is checked, so a link that passes through an
    attacker-writable directory is refused. The check is strict: a shared,
    world-writable directory is rejected even with the sticky bit (Linux
    ``/tmp``), so a trusted binary must live under a private root. NLTK's own
    scratch output goes through :func:`nltk.data.make_staging_dir`, which stages
    inside a private data root, never in ``/tmp``.

    A ``..`` in the caller's *path* is refused, never folded:
    ``os.path.abspath`` collapses it lexically before symlinks resolve, which
    would skip a link, and a tool location is never given one. A ``..`` inside
    a symlink's own text is folded the way the kernel folds it, to the real
    parent of the directory already resolved (never the lexical parent), so the
    Homebrew ``bin/dot -> ../Cellar/graphviz/<v>/bin/dot`` and Debian
    ``/usr/bin/dot -> ../sbin/libgvc6-config-update`` shapes resolve, and every
    directory descended into after it is checked as usual. The directory the
    ``..`` is applied to must itself be private and searchable, so a regular
    file, a link to one, or a directory the kernel may not search refuses it
    (the kernel's ENOTDIR or EACCES), never folded past. Every symlink met
    must be owned by us or root before its text is read, and the text may hold
    no control character.
    The chain is bounded by ``_MAX_LINK_HOPS`` (the kernel's ELOOP limit), so a
    loop is refused.

    When ``why`` is a list, the single reason for a refusal is appended to it,
    naming the check and the path that failed it. *_link* is the symlink whose
    text is being walked, as ``(link, text)``, None for the caller's own path.
    """
    if _hops > _MAX_LINK_HOPS:
        _note(why, f"symlink chain longer than {_MAX_LINK_HOPS} hops (a loop?)")
        return None
    text = _plain_path_text(path)
    if text is None:
        _note(why, f"{path!r} is not a str path")
        return None
    if "\x00" in text:
        _note(why, f"{text!r} contains a NUL byte")
        return None
    if not os.path.isabs(text):
        _note(why, f"{text!r} is not absolute (it would resolve against the CWD)")
        return None
    cur = os.sep
    for part in text.split(os.sep):
        if not part or part == os.curdir:  # '' and '.' are inert
            continue
        if part == os.pardir:
            if _link is None:  # the caller's own '..' is refused, never folded
                _note(why, f"{text!r} contains a '..' component")
                return None
            # a link's '..' steps to the real parent of `cur` (resolved, every
            # ancestor verified on the way down), out of a private directory the
            # kernel could search, else it is refused as the kernel would refuse it
            problem = _dotdot_base_problem(cur)
            if problem is not None:
                _note(
                    why,
                    f"{problem}: the '..' in symlink {_link[0]!r} -> "
                    f"{_link[1]!r} is applied to it",
                )
                return None
            cur = os.path.dirname(cur)
            continue
        if not is_private_dir(cur):  # the directory that holds `part`
            _note(why, _private_dir_problem(cur) or f"directory {cur!r} is not private")
            return None
        nxt = os.path.join(cur, part)
        try:
            st = os.lstat(nxt)
        except (OSError, ValueError) as exc:
            _note(why, f"{nxt!r} cannot be inspected ({exc})")
            return None
        if stat.S_ISLNK(st.st_mode):
            problem = _link_owner_problem(nxt, st)
            if problem is not None:
                _note(why, problem)
                return None
            try:
                link = os.readlink(nxt)
            except OSError as exc:
                _note(why, f"symlink {nxt!r} cannot be read ({exc})")
                return None
            problem = _link_text_problem(nxt, link)
            if problem is not None:
                _note(why, problem)
                return None
            # Re-resolve the target from the root (an absolute link replaces the
            # base; a relative one joins onto its holding dir), so every ancestor
            # of the target is checked too. Hop-bounded against symlink loops.
            nxt = _resolve_private(
                os.path.join(cur, link), _hops + 1, why=why, _link=(nxt, link)
            )
            if nxt is None:
                return None
        cur = nxt
    return cur


def resolve_trusted_executable(target):
    """Return the resolved path of *target* if no other unprivileged local user
    can substitute it before it runs, else None (CWE-426/CWE-427/CWE-732).

    POSIX: every directory from the root down to the target (following each
    symlink hop) must be private (:func:`is_private_dir`), every symlink on
    the way must be owned by us or root, no ``..`` may appear in the target
    (a link's own ``..`` is folded as the kernel does, see
    :func:`_resolve_private`), and the final target must be a REGULAR file
    owned by us or root with no group/world write bit
    (:func:`_private_stat`), checked on a descriptor opened with
    ``O_NOFOLLOW`` so the inode judged is the one at that path. The returned
    path is fully resolved, so callers should execute THAT, not the original
    name. A same-UID attacker and root are out of scope (they already control
    the process).

    Non-POSIX (Windows): best-effort (see :func:`_resolve_trusted_nonposix`). The
    POSIX ownership check cannot run and NLTK does not assume win32security for a
    DACL check, so this layer degrades to the others: ``find_binary_iter`` already
    refuses a CWD-relative match (the main CWE-426 vector on Windows, cf. GitPython
    CVE-2023-40590) and :func:`spawn_trusted` still refuses a shell and scrubs the
    environment. It does NOT fail closed, so Windows tool wrappers keep working.
    """
    return _resolve_trusted(target)


def _open_verified(real, why):
    """The ``fstat`` of *real* opened with ``O_NOFOLLOW`` (and ``O_NONBLOCK``,
    so a FIFO cannot stall the check), or None with the reason noted: the
    owner, mode and type judged are those of the inode at that path at the
    moment it was opened, and a symlink swapped in as the final component
    fails the open instead of being followed."""
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(real, flags)
    except (OSError, ValueError) as exc:
        _note(why, f"{real!r} cannot be opened for verification ({exc})")
        return None
    try:
        return os.fstat(fd)
    finally:
        os.close(fd)


def _same_inode(a, b):
    """Two stat results name one inode on one device."""
    return (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino)


def _resolve_trusted(target, why=None):
    """:func:`resolve_trusted_executable`, recording the reason for a refusal
    in the list *why* when one is given."""
    if os.name != "posix":
        return _resolve_trusted_nonposix(target, why)
    real = _resolve_private(target, why=why)
    if real is None:
        return None
    try:
        before = os.lstat(real)
    except (OSError, ValueError) as exc:
        _note(why, f"{real!r} cannot be inspected ({exc})")
        return None
    if not stat.S_ISREG(before.st_mode):
        _note(why, f"{real!r} is not a regular file")
        return None
    st = _open_verified(real, why)
    if st is None:
        return None
    if not _same_inode(before, st):
        _note(why, f"{real!r} changed while it was being verified")
        return None
    if not stat.S_ISREG(st.st_mode):
        _note(why, f"{real!r} is not a regular file")
        return None
    if not _private_stat(st):
        _note(
            why, _why_not_private(real, st, "file") or f"file {real!r} is not private"
        )
        return None
    return real


#: What a refused spawn tells the operator to check, after the exact reason.
_TRUST_HINT = (
    "NLTK runs only a regular file that no other local user could have planted "
    "or swapped: every directory and symlink from the root down to it, and the "
    "file itself, must be owned by you or root and be neither group- nor "
    "world-writable (chmod g-w,o-w), and a symlink chain must be short and "
    "loop-free."
)


def _refusal(target):
    """The reason *target* is refused, naming the check and the path that
    failed it, or None when it is accepted."""
    why = _Why()
    if _resolve_trusted(target, why) is not None:
        return None
    return "; ".join(why) if why else f"{target!r} is not a trusted executable"


def untrusted_executable_reason(target):
    """Why :func:`resolve_trusted_executable` refuses *target*: one sentence
    naming the check and the path that failed it, or None when it is trusted.

    Diagnostic only: the spawn executes what :func:`resolve_trusted_executable`
    returned, never a path from this second walk."""
    return _refusal(target)


def _plain_path_text(value):
    """The real characters of a ``str`` path-like *value* as an exact ``str``,
    or None if it is not a str path (int, None, list, and bytes, which the
    trusted resolvers have always refused: the finder decodes a bytes location
    before it gets here).

    ``os.fspath`` hands a ``str`` subclass back unchanged, so a subclass that
    overrides ``startswith``, ``__contains__`` or ``__getitem__`` would answer
    the trust checks with lies; copying out with ``str.__str__`` (which ignores
    a ``__str__`` override) makes every check run on the real value, exactly as
    :func:`_as_path_text` does for the data-path guards."""
    try:
        text = os.fspath(value)
    except TypeError:
        return None
    if not isinstance(text, str):
        return None
    if type(text) is not str:
        text = str.__str__(text)
    return text


def _resolve_trusted_nonposix(target, why=None):
    """Best-effort resolution on a non-POSIX platform (Windows).

    POSIX owner/mode bits do not describe who can write a path, and a real
    exec-trust answer needs the object's DACL (win32security), which NLTK does not
    assume as a dependency, so the ownership layer cannot be enforced here. Rather
    than fail closed (which would break every Windows tool wrapper), accept a
    regular file at the resolved absolute path and rely on the other layers:
    find_binary_iter refuses a CWD-relative match and spawn_trusted refuses a
    shell and scrubs the loader environment. No environment-derived root allowlist
    is consulted (that is not a trust boundary)."""
    text = _plain_path_text(target)
    if text is None or "\x00" in text:
        _note(why, f"{target!r} is not a NUL-free str path")
        return None
    try:
        real = os.path.realpath(text)
        st = os.stat(real)
    except (OSError, ValueError) as exc:
        _note(why, f"{text!r} cannot be inspected ({exc})")
        return None
    if not stat.S_ISREG(st.st_mode):
        _note(why, f"{real!r} is not a regular file")
        return None
    return real


def is_trusted_executable(target):
    """Boolean form of :func:`resolve_trusted_executable`."""
    return resolve_trusted_executable(target) is not None


#: Unicode categories that must never appear in a token handed to a line-oriented
#: tool: control characters (``Cc``), line/paragraph separators (``Zl``/``Zp``),
#: and lone surrogates (``Cs``, which cannot be UTF-8 encoded and would otherwise
#: raise UnicodeEncodeError as the token is written to the tool).
_LINE_UNSAFE_CATEGORIES = frozenset({"Cc", "Zl", "Zp", "Cs"})


def has_line_unsafe_char(token, allow_tab=False):
    """Return True if *token* holds a character unsafe to hand to a line-oriented
    external tool (CWE-93).

    Unsafe means any Unicode control character (category ``Cc``, covering the C0
    controls including TAB / CR / LF / NUL / the FS-GS-RS separators, the C1
    controls, ``DEL`` and ``NEL``), a line or paragraph separator (``Zl`` / ``Zp``:
    ``U+2028`` / ``U+2029``), or a lone surrogate (``Cs``). These are exactly the
    characters that add or truncate a line on the tool's stdin, split a field in a
    tab-separated stdout (TAB), or fail to UTF-8 encode (surrogate); the ``Cc`` +
    ``Zl`` + ``Zp`` set matches ``str.splitlines()`` so no line break slips past.
    Ordinary token content stays valid: letters, marks, numbers, punctuation,
    symbols, ordinary and non-breaking spaces, and the format characters used in
    real multilingual text (zero-width joiner / non-joiner, bidi marks) are never
    flagged, so those tokens keep working.

    ``allow_tab=True`` exempts a literal TAB, for a tool whose stdout is NOT
    tab-delimited and that treats a tab as ordinary in-line whitespace (e.g. REPP
    sentences, candc input lines). It stays blocked by default because a tab in a
    token corrupts a tab-separated output line (Senna, hunpos).

    Accepts ``str`` or ``bytes``. For ``bytes`` only the C0 controls and ``DEL``
    are detected, because the C1 controls and the Unicode separators encode to
    bytes ``0x80`` through ``0xBF`` that also serve as UTF-8 continuation bytes;
    decode the bytes and pass the ``str`` to check those in full.
    """
    if isinstance(token, (bytes, bytearray)):
        return any(
            (b < 0x20 or b == 0x7F) and not (allow_tab and b == 0x09) for b in token
        )
    # Judge the real characters: a str subclass can lie in __iter__ and
    # __contains__ (and str() of another object may hand back such a subclass),
    # and str.__str__ copies the text out without consulting it.
    text = str.__str__(token if isinstance(token, str) else str(token))
    # str.isprintable is false for every Cc / Cs / Zl / Zp character (and for
    # some safe ones, which fall through to the category rule), so a printable
    # token is safe by the same rule at a fraction of the per-character cost.
    if text.isprintable():
        return False
    return any(
        unicodedata.category(ch) in _LINE_UNSAFE_CATEGORIES
        and not (allow_tab and ch == "\t")
        for ch in text
    )


def safe_env():
    """A minimal child environment for a trusted binary: the _ENV_KEEP names plus
    a PATH that resolves no command.

    Deny-by-default WHITELIST: everything outside _ENV_KEEP is dropped, so a
    loader/interpreter variable (LD_*, DYLD_*, PYTHON*, PERL5LIB, GCONV_PATH,
    LOCPATH, NLSPATH, TERMINFO, IFS, ...) is removed even if no denylist named it.
    PATH is replaced with :data:`_LOCKED_PATH` so the child cannot resolve
    ``sh``/``python``/any helper by bare name (a rich PATH is exactly what turns
    one leaked writable directory, or a shell-out on attacker input, into full
    command execution), while never being empty (an empty/unset PATH is searched
    as the current directory, so a planted ``./tool`` would run, CWE-426). There
    is no ``extra`` parameter, so nothing dropped here can be reintroduced.

    This scrubs the ENVIRONMENT only; it is one layer, not the whole defense. The
    binary's own trust (that it cannot be swapped) is :func:`resolve_trusted_
    executable`'s job, and a child that loads a plugin or config from the current
    working directory is the caller's concern (pass ``cwd=``). The kept identity
    variables (HOME, SHELL, TZ) can still steer a tool's OWN config lookups; they
    are retained because they are not loader-injection vectors and dropping them
    breaks ordinary tools. A caller whose tool genuinely must find system
    utilities by name should pass its own ``env`` with a PATH of validated,
    non-writable directories.
    """
    env = {k: v for k, v in os.environ.items() if k in _ENV_KEEP}
    env["PATH"] = _LOCKED_PATH
    return env


def spawn_trusted(target, args=(), **popen_kw):
    """Verify *target* with :func:`resolve_trusted_executable` and start it with
    :class:`subprocess.Popen`, raising :class:`TrustError` if it is untrusted.

    ``shell`` may not be set (a shell would re-interpret the command); ``env``
    defaults to :func:`safe_env` and ``close_fds`` to True. The resolved path is
    what gets executed (``executable=``); argv[0] is the verified path the
    caller invoked, as the kernel passes it, because a multi-call binary
    chooses what to be from that name (Debian's ``/usr/bin/dot`` is a link to
    ``libgvc6-config-update``, which refuses to run under its own name).

    Executing the resolved path is race-free against the in-scope attacker
    (another unprivileged local user). :func:`resolve_trusted_executable` has
    already proved that every directory from the root down to the target is
    owned by us or root and is not writable by anyone else, so no such user can
    substitute the binary, or any component of its path, between the check and
    the exec. A same-uid process and root are out of scope: they already control
    this process, so no exec-time trick would contain them. This is why no
    ``/proc/self/fd`` fexecve dance is used; it would only harden that
    out-of-scope race while adding a Linux-only, magic-symlink exec path.
    """
    if popen_kw.get("shell"):
        raise ValueError(
            "Security Violation [spawn_trusted]: shell=True is refused; a shell "
            "would re-interpret the trusted command on caller-supplied args "
            "(CWE-78). Pass an argv list and no shell."
        )
    popen_kw.setdefault("env", safe_env())
    popen_kw.setdefault("close_fds", True)

    # A path-like is read once (``__fspath__`` may answer differently on a
    # second call): the text checked is the text run, and the one the refusal
    # explains. A non-str target is passed on as it is and refused as before.
    text = _plain_path_text(target)
    probe = target if text is None else text
    real = resolve_trusted_executable(probe)
    if real is None:
        reason = _refusal(probe) or "refused by the trust check"
        raise TrustError(
            f"refusing to execute untrusted path: {target!r}: {reason}. {_TRUST_HINT}"
        )
    # argv[0] is data for the program, not a lookup: the inode run is `real`
    invoked = probe if isinstance(probe, str) else real
    return subprocess.Popen([invoked, *args], executable=real, **popen_kw)


def _get_allowed_roots():
    """Dynamically determines allowed directories based on NLTK data paths."""
    global _ALLOWED_ROOTS_CACHE, _LAST_DATA_PATHS

    current_paths = []
    if "nltk.data" in sys.modules:
        # Accessing nltk.data.path via sys.modules to avoid top-level circularity
        current_paths = list(getattr(sys.modules["nltk.data"], "path", []))

    env_paths = os.environ.get("NLTK_DATA", "")
    current_state = (current_paths, env_paths)

    if _ALLOWED_ROOTS_CACHE is not None and _LAST_DATA_PATHS == current_state:
        return _ALLOWED_ROOTS_CACHE

    roots = set()
    for p in current_paths + env_paths.split(os.pathsep):
        if p:
            try:
                # Handle both string paths and PathPointer objects
                raw_p = p.path if hasattr(p, "path") else p
                roots.add(Path(str(raw_p)).expanduser().resolve())
            except (OSError, ValueError, RuntimeError):
                continue

    candidate_locs = ["~/nltk_data", "/usr/share/nltk_data"]

    for loc in candidate_locs:
        try:
            p = Path(loc).expanduser().resolve()
            if p.exists():
                roots.add(p)
        except (OSError, ValueError, RuntimeError):
            continue

    # The system temp directory is trusted ONLY when it is private to the current
    # user.  A *shared, world-writable* temp dir (Linux ``/tmp``, mode ``1777``)
    # must not be an allowed root: a local attacker could plant trusted-looking
    # data there (CWE-377/CWE-378, GHSA-p4rw follow-up).  A *private* per-user
    # temp dir (macOS ``/var/folders/...`` mode ``0700``, Windows ``%TEMP%`` under
    # the user profile, or a private Linux ``$TMPDIR``) is safe and is where
    # NLTK / its test-suite legitimately stage temporary corpora, so it is kept.
    try:
        tmp = Path(tempfile.gettempdir()).resolve()
        if is_private_dir(tmp):
            roots.add(tmp)
    except (OSError, ValueError, RuntimeError):
        pass

    _ALLOWED_ROOTS_CACHE = roots
    _LAST_DATA_PATHS = current_state
    return roots


def _exact_path_text(value, context="NLTK"):
    """The characters a native open would see for ``value``, as an exact str.

    A ``str`` subclass can override ``__str__`` (or carry a ``path`` attribute)
    to show one path while ``shelve``, ``sqlite3`` or ``os.open`` use its real
    characters, so a check that trusted ``str(value)`` validated one file and
    let another be opened. ``str.__str__`` ignores every override. A non-str
    object is read through ``__fspath__`` when it has one, since that is what a
    native open uses; if it also carries a ``path`` attribute naming something
    else, the object is refused outright rather than validated on one face and
    opened on the other. A pointer with only a ``path`` attribute (a dataset
    pointer) is taken from that attribute, as :func:`open` does.
    """
    if isinstance(value, str):
        return str.__str__(value)
    shown = getattr(value, "path", None)
    shown = str.__str__(shown) if isinstance(shown, str) else None
    if hasattr(value, "__fspath__"):
        try:
            real = os.fspath(value)
        except TypeError as exc:
            raise PermissionError(
                f"Security Violation [{context}]: {value!r} is not a filesystem path"
            ) from exc
        if isinstance(real, bytes):
            real = os.fsdecode(real)
        real = str.__str__(real)
        if shown is not None and shown != real:
            raise PermissionError(
                f"Security Violation [{context}]: path object names two different "
                f"files ({shown!r} via .path, {real!r} via __fspath__); refusing it"
            )
        return real
    if shown is not None:
        return shown
    return str(value)


def validate_path(path_input, context="NLTK", required_root=None):
    """
    Ensures file access is restricted to allowed data directories.

    :param path_input: The path to validate.
    :param context: Diagnostic context for warnings/errors.
    :param required_root: If provided, enforces that the path is strictly
                          within this specific directory (scoped sandbox).

    A whitespace-only path is NOT waved through: ``"   "`` is a legal relative
    filename, so skipping it let a caller-supplied path reach ``os.open`` with no
    containment check and create/truncate that file in the working directory,
    outside every allowed root (GHSA-8mgp-746c-j5xp). Only an empty/absent path
    (nothing to open) and a file descriptor short-circuit here.
    """
    # An *empty* path is a no-op (nothing can open it), but a blank-but-non-empty
    # one names a real file, so it must be validated like any other path.
    if isinstance(path_input, int) or not path_input:
        return
    try:
        raw = _exact_path_text(path_input, context)

        # A NUL byte truncates a path in every C filesystem API and can never be
        # legitimate; refuse it explicitly (Path.resolve() surfaces it only on some
        # platforms/versions, so the except-branch check below could be skipped).
        if "\x00" in raw:
            msg = (
                f"Security Violation [{context}]: NUL byte in path is not "
                f"allowed: {raw!r}"
            )
            if ENFORCE:
                raise PermissionError(msg)
            warnings.warn(sanitize_terminal(msg), RuntimeWarning, stacklevel=3)
            return

        # Reject a URL outright: no caller validates a network URL here, and
        # "http://../.." is a kernel traversal, not a host (GHSA-8mgp-746c-j5xp).
        if _URL_SCHEME_RE.match(raw):
            msg = (
                f"Security Violation [{context}]: a URL was passed to a "
                f"filesystem path check: {raw!r}. Use nltk.pathsec.urlopen() "
                "for network I/O."
            )
            if ENFORCE:
                raise PermissionError(msg)
            warnings.warn(sanitize_terminal(msg), RuntimeWarning, stacklevel=3)
            return
        if _FILE_SCHEME_RE.match(raw):
            parsed = urlparse(raw)
            # urllib opens Request.selector (keeps ?/#/;) but urlparse().path
            # drops them -- that would validate a different file than opens.
            if parsed.query or parsed.fragment or ";" in parsed.path:
                raise PermissionError(
                    f"Security Violation [{context}]: ambiguous file URL "
                    f"(query/fragment/params) not allowed: {raw!r}"
                )
            raw = unquote(parsed.path)
            if not raw:
                # "file://evil" parses as netloc="evil" with an EMPTY path, so
                # there is nothing to validate while the caller still holds the
                # original string and opens it as the relative path "file:/evil".
                raise PermissionError(
                    f"Security Violation [{context}]: file URL {path_input!r} has "
                    "no path component; it is not a usable filesystem path"
                )

        # Resolve path to catch symlink escapes
        try:
            target = Path(raw).resolve()
        except (OSError, ValueError):
            # Fallback for virtual paths inside ZIPs (e.g. corpora/foo.zip/file.txt).
            # This validates only the prefix up to ".zip", so it must never be
            # reached by a path that can still traverse: resolve() also fails on a
            # NUL (ValueError) and on an over-long component (ENAMETOOLONG), and
            # "<root>/ok.zip/<5000 chars>/../../../etc/passwd" would then be
            # approved on its harmless prefix while normpath() collapses the long
            # component and leaves /etc/passwd for the caller to open.
            if "\x00" in raw or ".." in raw.replace("\\", "/").split("/"):
                msg = (
                    f"Security Violation [{context}]: unresolvable path with a "
                    f"traversal or NUL component: {raw!r}"
                )
                if ENFORCE:
                    raise PermissionError(msg)
                warnings.warn(sanitize_terminal(msg), RuntimeWarning, stacklevel=3)
                return
            lower_raw = raw.lower()
            if ".zip" in lower_raw:
                zip_idx = lower_raw.find(".zip") + 4
                target = Path(raw[:zip_idx]).resolve()
            else:
                target = Path(raw)

        # LAYER 1: Scoped Sandbox (PR #3528 Integration)
        # This resolves both target and root to block symlink-based escapes.
        if required_root:
            root_raw = _exact_path_text(required_root, context)
            scoped_root = Path(root_raw).resolve()
            if not (target == scoped_root or target.is_relative_to(scoped_root)):
                # Raise ValueError to match NLTK's historical CorpusReader error type
                raise ValueError(
                    f"Security Violation [{context}]: Path {target} escapes root {scoped_root}"
                )

        # LAYER 2: Global NLTK_DATA Sandbox
        allowed_roots = _get_allowed_roots()
        if any(target == root or target.is_relative_to(root) for root in allowed_roots):
            return

        # CWD Fallback (Explicit Opt-In for ENFORCE mode)
        try:
            cwd = Path(os.getcwd()).resolve()
            if target == cwd or target.is_relative_to(cwd):
                if any(cwd == root for root in allowed_roots):
                    return
                msg = (
                    f"Security Violation [{context}]: CWD access restricted in ENFORCE mode. "
                    "Authorize via: nltk.data.path.append('.')"
                )
                if ENFORCE:
                    raise PermissionError(msg)
                else:
                    warnings.warn(
                        f"Security Warning [{sanitize_terminal(context)}]: Path {sanitize_terminal(target)} allowed via CWD.",
                        RuntimeWarning,
                        stacklevel=3,
                    )
                    return
        except (OSError, ValueError):
            pass

        # The refused path is attacker-controlled and the exception text is
        # shown on a terminal by the default excepthook, so it is sanitised
        # for the raise as well as for the warning.
        msg = (
            f"Security Violation [{sanitize_terminal(context)}]: "
            f"Unauthorized path {sanitize_terminal(target)}"
        )
        if ENFORCE:
            raise PermissionError(msg)
        else:
            warnings.warn(sanitize_terminal(msg), RuntimeWarning, stacklevel=3)
    except (PermissionError, ValueError):
        raise
    except Exception:
        if ENFORCE:
            raise


# O_NOFOLLOW on a symlink, and O_RDONLY on a socket / write-only FIFO, fail with
# these; they mean "refused by the hardening", not "this file is broken".
_REFUSING_ERRNOS = frozenset(
    e
    for e in (
        getattr(errno, "ELOOP", None),
        getattr(errno, "EMLINK", None),
        getattr(errno, "ENXIO", None),
        getattr(errno, "EOPNOTSUPP", None),
        getattr(errno, "ENOTSUP", None),
    )
    if e is not None
)


# On Windows these names are devices wherever they appear, so "<root>\NUL" is
# the null device rather than a file inside the root, whatever the path says.
# CONIN$ and CONOUT$ are the console, and COM and LPT take superscript digits.
_WINDOWS_RESERVED_NAMES = frozenset(
    ["CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"]
    + [f"COM{n}" for n in "123456789\u00b9\u00b2\u00b3"]
    + [f"LPT{n}" for n in "123456789\u00b9\u00b2\u00b3"]
)


def _is_windows_device_name(raw):
    """True if the final component of *raw* names a Windows character device."""
    if os.name == "posix":
        return False
    leaf = raw.replace("/", "\\").rsplit("\\", 1)[-1]
    return leaf.split(".", 1)[0].strip().upper() in _WINDOWS_RESERVED_NAMES


# The characters zipfile replaces with "_" when it extracts on Windows.
_WINDOWS_UNWRITABLE = str.maketrans(':<>|"?*', "_______")


def _reject_colliding_members(members, context="zip member"):
    """Refuse an archive with two members that collide on a case-insensitive or
    unicode-normalizing filesystem.

    On macOS (APFS) and Windows, ``pkg/Weights.json`` and ``pkg/weights.json``,
    or an NFC and an NFD spelling of the same name, map to ONE file: the second
    member silently overwrites the first. A package could ship a benign-looking
    ``Weights.json`` for a reviewer to read and a colliding ``weights.json`` that
    replaces it with a poisoned model. A legitimate archive never contains such a
    pair, so any collision is refused (CWE-22 / resource poisoning).
    """
    import unicodedata

    def _refuse(first, second, why):
        raise ValueError(
            f"Security Violation [{context}]: members {first!r} and {second!r} "
            f"{why}, so one would silently overwrite the other (resource "
            "poisoning)."
        )

    # Keyed the way the hardened extractor writes: a backslash is a separator
    # and empty or "." parts vanish, so "a//b" and "a/./b" are "a/b" as well.
    def _fold(parts):
        """The parts as a target filesystem stores them: NFKC, case folded,
        without the trailing dots and spaces Windows strips, and with the
        ':<>|"?*' zipfile writes as "_" on Windows."""
        return unicodedata.normalize(
            "NFKC",
            "/".join(
                (p.rstrip(" .") or p).translate(_WINDOWS_UNWRITABLE) for p in parts
            ),
        ).casefold()

    seen, parents = {}, {}
    for name in members:
        text = name.filename if hasattr(name, "filename") else str(name)
        parts = [p for p in text.replace("\\", "/").split("/") if p not in ("", ".")]
        if not parts:
            continue  # an empty name is refused by the extractor itself
        key = _fold(parts)
        is_dir = text.endswith("/")
        if key in seen:
            other, other_is_dir = seen[key]
            if other != text:
                _refuse(
                    other,
                    text,
                    "collide on a case-insensitive or normalizing filesystem",
                )
            if not (is_dir and other_is_dir):
                # zipfile resolves both to the LAST entry, while a reviewer's
                # tool may show the first: a duplicate file is ambiguous.
                _refuse(other, text, "are the same file listed twice")
        seen[key] = (text, is_dir)
        for depth in range(1, len(parts)):
            parents.setdefault("/".join(parts[:depth]), text)
    # A file that is also a parent directory of another member: one of the two
    # fails half way through an extraction that has already written files.
    folded = {_fold(parent.split("/")): member for parent, member in parents.items()}
    for key, (text, is_dir) in seen.items():
        if not is_dir and key in folded:
            _refuse(text, folded[key], "are a file and a directory of one name")


def _reject_url_shaped(raw, context):
    """Refuse a URL where a filesystem path is expected.

    ``validate_path`` rewrites a ``file:`` URL to its path component before
    checking it, but the caller still holds (and the tool still opens) the
    original string. A filesystem path is never a URL, so refusing the whole
    shape here removes that validate-one-thing/open-another gap outright.
    """
    if _URL_SCHEME_RE.match(raw) or _FILE_SCHEME_RE.match(raw):
        raise PermissionError(
            f"Security Violation [{context}]: {raw!r} is a URL, not a filesystem "
            "path; the tool would open it verbatim as a relative path"
        )


def _as_path_text(value, context, error=ValueError):
    """Resolve a caller value to a ``str`` path EXACTLY ONCE.

    ``__fspath__`` is allowed to return a different answer on every call, so a
    guard that calls it separately from the code that uses the path validates one
    file while the tool opens another. Every caller must validate and then use
    the single string returned here, never the original object.

    Also turns a non-path (int, None, list) and a ``bytes`` path into a clean
    security rejection instead of a TypeError that would escape a caller's
    ``except (ValueError, PermissionError)``.
    """
    try:
        text = os.fspath(value)
    except TypeError as exc:
        raise error(
            f"Security Violation [{context}]: {value!r} is not a filesystem path."
        ) from exc
    if isinstance(text, bytes):
        # A bytes path is a legal spelling on POSIX, so decode it rather than
        # refusing. os.fsdecode would call the value's own decode(), which a bytes
        # subclass can override; the unbound bytes.decode reads the real bytes.
        try:
            text = bytes.decode(
                text, sys.getfilesystemencoding(), sys.getfilesystemencodeerrors()
            )
        except (UnicodeDecodeError, ValueError) as exc:
            raise error(
                f"Security Violation [{context}]: {text!r} is not decodable as a "
                "filesystem path."
            ) from exc
    # os.fspath() hands back a str SUBCLASS unchanged, so every check below would
    # run on attacker-controlled methods: a subclass overriding startswith,
    # replace, split or __contains__ passes all of them while carrying a hostile
    # value. str.__str__ is used rather than str(): it ignores a __str__ override
    # and yields an exact str holding the real characters.
    if type(text) is not str:
        text = str.__str__(text)
    return text


def _reject_bad_name_syntax(text, context, error=ValueError):
    """Syntactic checks shared by every caller-supplied model or tool path.

    None of these can be a legitimate model, corpus or output file, so they are
    refused before the value is treated as a path at all. ``..`` is checked after
    folding ``\\`` to ``/``: a backslash is an ordinary filename character on
    POSIX but a separator on Windows, so ``..\\..\\etc`` has to be rejected on both.
    """

    def _refuse(why):
        # The exception type is the caller's convention: validate_model_resource
        # reports a malformed value as ValueError, while the tool-path guards
        # report every refusal as PermissionError.
        raise error(f"Security Violation [{context}]: {text!r} {why}.")

    if not text or not text.strip():
        _refuse("is empty")
    # A NUL truncates the path in a tool's native layer, so "good.ser.gz\0evil"
    # can name a different file there than it does here.
    if "\x00" in text:
        _refuse("contains a NUL byte")
    # Python 3.14's url2pathname follows the WHATWG rules and STRIPS tab, LF and
    # CR, so ".\n./x" passes a '..' check here and becomes "../x" downstream.
    if any(character in text for character in "\t\n\r\x0b\x0c"):
        _refuse(
            "contains a control character; these are stripped by URL-to-path "
            "conversion on Python 3.14 and can turn into a '..' traversal"
        )
    # A leading '-' would be parsed as another option by the tool we hand it to.
    if text.startswith("-"):
        _refuse("looks like a command-line option (argument injection)")
    # Stanford's loaders will fetch a URL; only local resources are permitted.
    if "://" in text or text.lower().startswith(("file:", "jar:")):
        _refuse("is a URL; only local resources are permitted")
    # Nothing downstream expands '~', but a sink that did would reach $HOME.
    if text.startswith("~"):
        _refuse("starts with '~'; pass an already-expanded path")
    # A Windows UNC path reaches a remote share.
    if text.startswith("\\\\") or text.startswith("//"):
        _refuse("is a UNC path; only local resources are permitted")
    if ".." in text.replace("\\", "/").split("/"):
        _refuse("contains a '..' component; it may not traverse out of the namespace")
    # ':' names an NTFS alternate data stream, and "C:name" is drive-RELATIVE
    # ("name in the current directory of drive C"), so it escapes the validated
    # location. Both are Windows-only: on POSIX ':' is an ordinary filename
    # character and refusing it would break legitimate names.
    if os.name != "posix" and ":" in text and not redos.match(r"^[A-Za-z]:[\\/]", text):
        _refuse("contains ':', which names an NTFS alternate data stream")
    # On Windows a leading separator with no drive is relative to the CURRENT
    # drive, so it names a different file than the same string does on POSIX.
    if os.name != "posix" and redos.match(r"^[\\/]", text):
        _refuse("is relative to the current drive; give a full path with a drive")
    # Windows silently strips a trailing dot or space, so "evil.mco." is checked
    # as one name and opened as another. Refused everywhere for determinism.
    if text != text.rstrip(". "):
        _refuse("ends with a dot or space, which Windows silently strips")
    # On Windows these resolve to a device (a serial port, the null device) no
    # matter which directory they appear in. On POSIX they are ordinary
    # filenames, so refusing them there would be an over-block.
    if os.name != "posix":
        components = text.replace("\\", "/").split("/")
        for component in components:
            if not component:
                continue
            # A device name is reserved in ANY directory, and an 8.3 short name
            # (PROGRA~1) aliases a different long name, so both must be checked on
            # every component, not just the final one: "dir/PROGRA~1/x" traverses
            # through the alias.
            if (
                component.split(".")[0].upper() in _WINDOWS_DEVICE_NAMES
                or component.upper() in _WINDOWS_DEVICE_NAMES
            ):
                _refuse(f"contains a reserved Windows device ({component!r})")
            if redos.search(r"~[0-9]", component):
                _refuse("contains an 8.3 short name, which aliases another file")


def validate_model_resource(model_path, context="NLTK model"):
    """Bound a caller-supplied model argument that may be a *resource name*.

    Several JVM wrappers (Stanford parser/tagger/segmenter) accept the same
    ``-model`` argument as either a filesystem path or a jar-internal classpath
    resource, e.g. the default
    ``edu/stanford/nlp/models/lexparser/englishPCFG.ser.gz``. Bounding every value
    with :func:`validate_path` would break the jar-internal defaults, and skipping
    validation entirely lets an attacker hand the JVM any file on disk.

    So: a plain resource name is left alone, any real filesystem path is bounded to
    the NLTK data roots, and a value that is neither (empty, an option-looking
    token, a URL, or a ``..`` traversal) is refused outright so that a
    resource-looking name cannot traverse out of the jar namespace.

    ``..`` is checked after folding ``\\`` to ``/``: a backslash is an ordinary
    filename character on POSIX but a separator on Windows, so ``..\\..\\etc`` has
    to be rejected on both.

    :param model_path: the model argument as supplied by the caller
    :param context: label used in the security-violation message
    :raises ValueError: if the value is empty, option-like, a URL, or traverses
    :raises PermissionError: if it is a filesystem path outside the data roots
    """
    text = _as_path_text(model_path, context)
    _reject_bad_name_syntax(text, context)

    # Only a real filesystem path is sandboxed; a bare resource name is not a
    # path. A bare name is deliberately NOT probed against the CWD: doing so made
    # the default `malt_temp.mco` resolve to whatever happened to sit in the
    # user's directory, which is exactly what older NLTK versions left there.
    has_directory = bool(os.path.dirname(text.replace("\\", "/")))
    if os.path.isabs(text) or (has_directory and os.path.exists(text)):
        validate_path(text, context=context)
        _reject_aliased_or_special(text, context)
    return text


def _reject_aliased_or_special(text, context, check_links=False):
    """Physical checks on a path that already passed :func:`validate_path`.

    A FIFO, socket or device planted in a data root would block the reader
    forever, so only regular files and directories are accepted. Directories stay
    legal, since corpora are passed as directories.

    ``check_links`` additionally refuses a hardlinked file. ``realpath()`` cannot
    see a hardlink, so an in-root alias of an outside file passes every
    name-based check and the tool would overwrite the original. This is only
    applied to paths the tool *writes*: for a read it is not an escalation (the
    link can only be created by someone who can already write to the data root),
    and rejecting ``st_nlink > 1`` outright would refuse ordinary
    hardlink-deduplicated data such as ``cp -l`` or ``rsync --link-dest`` trees,
    including the original file.

    A path that does not exist yet (an output file) has nothing to check.
    """
    try:
        info = os.stat(text)
    except OSError:
        return
    if check_links and stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
        raise PermissionError(
            f"Security Violation [{context}]: {text!r} has {info.st_nlink} hard "
            "links, so writing it may overwrite a file outside the trusted NLTK "
            "data roots."
        )
    if not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)):
        raise PermissionError(
            f"Security Violation [{context}]: {text!r} is not a regular file or "
            "directory; reading it could block indefinitely."
        )


def validate_tool_path(
    path_input,
    context="NLTK tool",
    *,
    for_write=False,
    must_exist=True,
    max_bytes=None,
    require_private=False,
):
    """Bound a filesystem path handed to an external tool to read or write.

    Unlike :func:`validate_model_resource` this never accepts a bare resource
    name: the value must be a real path inside the NLTK data roots. Use it for
    arguments a tool opens directly, where an unbounded value is an arbitrary
    file read and, for a write destination, an arbitrary file write.

    :func:`validate_path` alone is not enough for these sinks, because it only
    answers "does this NAME resolve inside a root". This additionally:

    * runs the shared name checks (empty, NUL, control characters, option-shaped,
      URL, ``~``, UNC, ``..``, NTFS stream, drive-relative, Windows device);
    * refuses a hardlinked write target, whose inode may live outside the root;
    * opens an existing path with ``O_NOFOLLOW|O_NONBLOCK`` and requires a
      *regular* file with ``st_nlink == 1``, then re-validates the descriptor's
      own kernel path, so a symlink or an intermediate directory swapped in after
      the name check is refused (CWE-59);
    * refuses a FIFO, socket, device or directory, whose open would block forever
      or stream unbounded data (CWE-400);
    * with ``max_bytes``, refuses an over-large regular file the tool would load
      whole into memory (a model-size bomb, CWE-400);
    * with ``require_private``, refuses a file that is group/world-writable or not
      owned by the caller or root, which another local user could plant or swap
      before the tool parses it (CWE-426/CWE-732; POSIX only, best-effort on
      Windows like the executable-trust check).

    A path-taking sink can never be fully race-free, since the callee re-resolves
    the name, but every attack that does not require winning that race is
    refused.

    The resolved string is RETURNED and callers must build their argv from it:
    ``__fspath__`` may answer differently on every call, so re-reading the
    original would let the tool open a file the guard never saw.

    :param path_input: the path about to be handed to the tool
    :param context: diagnostic context for the raised error
    :param for_write: True when the tool will write the path, which additionally
        refuses a hardlinked file that could alias a target outside the roots
    :param must_exist: when False a non-existent path is accepted after the
        containment check, for a destination the tool will create
    :raises ValueError: if the value is empty, option-like, a URL or traverses
    :raises PermissionError: if the path is not usable safely
    """
    if isinstance(path_input, int):
        return path_input
    text = _as_path_text(path_input, context, error=PermissionError)
    _reject_bad_name_syntax(text, context, error=PermissionError)
    _reject_url_shaped(text, context)
    validate_path(text, context=context)
    _reject_aliased_or_special(text, context, check_links=for_write)
    _reject_unsafe_open(
        text, context, must_exist, max_bytes=max_bytes, require_private=require_private
    )
    return text


def _reject_oversize(st, raw, context, max_bytes):
    """Refuse a file whose size exceeds *max_bytes* (CWE-400). ``st`` is the stat
    of the already-validated regular file, so this reads the size that was open,
    not a re-resolved name."""
    if max_bytes is not None and st.st_size > max_bytes:
        raise PermissionError(
            f"Security Violation [{context}]: file {raw!r} is {st.st_size} bytes, "
            f"over the {max_bytes}-byte tool-model limit; a file this large in a "
            f"data root would exhaust memory in the tool's parser (CWE-400)."
        )


def _reject_tamperable(st, raw, context, require_private, fd=None):
    """POSIX: refuse a file another local user could plant or swap. ``st`` is the
    fstat of the already-opened (O_NOFOLLOW) fd, so the owner/mode checked is the
    file the tool will read, not a re-resolved name (CWE-426/CWE-732)."""
    trusted = is_trusted_data_fd(fd, st) if fd is not None else _private_stat(st)
    if require_private and os.name == "posix" and not trusted:
        raise PermissionError(
            f"Security Violation [{context}]: file {raw!r} is group/world-writable "
            f"or not owned by you or root; another local user could plant or swap "
            f"the model content the tool then parses (CWE-426/CWE-732). Remove the "
            f"group/world write bits (chmod go-w) or copy it somewhere private."
        )


def _reject_unsafe_open(
    raw, context, must_exist, max_bytes=None, require_private=False
):
    """Open-time hardening for a path already bounded by :func:`validate_path`.

    Closes the window between the name check and the tool's own open: an
    intermediate directory or the leaf itself may be swapped for a symlink in
    between, which no name-based check can see. When *max_bytes* is set, also
    refuses an over-large regular file (a model-size memory bomb, CWE-400); when
    *require_private* is set, refuses a file another local user could tamper with
    (CWE-426/CWE-732).
    """
    if not ENFORCE:
        return
    if os.name != "posix":
        # No O_NOFOLLOW/fstat here, so the symlink-swap race stays open on
        # Windows, but a stat still refuses a directory or device.
        try:
            st = os.stat(raw)
        except FileNotFoundError:
            if must_exist:
                raise
            return
        if not stat.S_ISREG(st.st_mode):
            raise PermissionError(
                f"Security Violation [{context}]: path {raw!r} is not a regular file"
            )
        # The same hardlink refusal the POSIX branch applies through fstat:
        # st_nlink is reported on Windows too, so an in-root alias of an
        # outside inode is turned away on every platform, read or write.
        if st.st_nlink > 1:
            raise PermissionError(
                f"Security Violation [{context}]: refusing multiply-linked file "
                f"{raw!r} (st_nlink={st.st_nlink}); a hardlink names an inode that "
                "may live outside the sandbox (CWE-59)"
            )
        _reject_oversize(st, raw, context, max_bytes)
        _reject_tamperable(st, raw, context, require_private)
        return

    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(raw, flags)
    except FileNotFoundError:
        if must_exist:
            raise
        return
    except NotADirectoryError:
        if must_exist:
            raise
        return
    except OSError as e:
        # Only the errnos the hardening flags produce are a security refusal;
        # anything else (ENAMETOOLONG, EACCES, ...) is a plain OS error.
        if e.errno in _REFUSING_ERRNOS:
            raise PermissionError(
                f"Security Violation [{context}]: refusing path {raw!r}: "
                f"{e.strerror} (symlink or non-regular file, CWE-59)"
            ) from e
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PermissionError(
                f"Security Violation [{context}]: path {raw!r} is not a "
                "regular file (a FIFO/socket/device/directory can block the "
                "loader forever or stream unbounded data, CWE-400)"
            )
        if st.st_nlink > 1:
            raise PermissionError(
                f"Security Violation [{context}]: refusing multiply-linked file "
                f"{raw!r} (st_nlink={st.st_nlink}); a hardlink names an inode that "
                "may live outside the sandbox (CWE-59)"
            )
        _reject_oversize(st, raw, context, max_bytes)
        _reject_tamperable(st, raw, context, require_private, fd=fd)
        actual = _fd_realpath(fd)
        validate_path(
            actual if actual is not None else os.path.realpath(raw), context=context
        )
    finally:
        os.close(fd)


def validate_tool_dir(path_input, context="NLTK tool", *, require_private=False):
    """Validate a *directory* a tool or NLTK itself will write model files into.

    The file-shaped physical checks in :func:`validate_tool_path` do not apply
    (the leaf is a directory and may not exist yet), but the string-shaped ones
    do. It shares :func:`_as_path_text` and :func:`_reject_bad_name_syntax` with
    that guard, so a caller value resolves to a plain ``str`` exactly once (a
    frozen ``__fspath__``, never a re-read one) and the same name refusals (blank,
    NUL, option-shaped, URL, ``..``, NTFS stream, drive-relative, Windows device)
    run before containment.

    With ``require_private`` the directory is one an external tool READS its
    data from (a model, dictionary or resource tree handed to a subprocess),
    so it must exist and be a real directory rather than a symlink or a
    Windows junction, and everything beneath it must be a regular file or a
    subdirectory (no symlink, junction, FIFO, socket or device). On POSIX it
    and everything beneath it must also be private: owned by the caller or
    root with no group/world write bit. Otherwise another local user could
    plant or swap the files the tool then parses (CWE-426/CWE-732, and CWE-59
    for a symlink). The walk runs on every platform and is bounded by
    :data:`MAX_TOOL_DIR_ENTRIES`.
    """
    text = _as_path_text(path_input, context, error=PermissionError)
    _reject_bad_name_syntax(text, context, error=PermissionError)
    _reject_url_shaped(text, context)
    validate_path(text, context=context)
    if require_private:
        _reject_tamperable_dir(text, context)
    # Returned for the same reason as validate_tool_path: the caller must build
    # from the checked string, not re-read a value that can resolve differently.
    return text


def validate_tool_data_dir(path_input, context="NLTK tool data"):
    """Validate a directory an external tool READS natively that lives beside
    its binary rather than in a data root: SENNA's ``-path`` data dir, REPP's
    config tree, the C&C ``models`` tree. It gets the trust the binary gets
    from :func:`resolve_trusted_executable` (absolute, every directory from
    the root down private, every symlink on the way ours) and the member
    checks of :func:`validate_tool_dir` (a real directory, no symlink,
    junction, special file or hardlink inside, everything private, bounded).
    Returns the resolved ``str`` the caller must hand the tool, never the
    value it was given (GHSA-fg9w-wfp5-j933). Containment in a data root is
    not asked for: the install is where the operator put it, as for the
    binary; off POSIX the path is resolved and the member walk still runs.
    """
    text = _as_path_text(path_input, context, error=PermissionError)
    _reject_bad_name_syntax(text, context, error=PermissionError)
    if not os.path.isabs(text):
        raise PermissionError(
            f"Security Violation [{context}]: {text!r} is not absolute; a tool "
            "data directory would resolve against the working directory"
        )
    if os.name == "posix":
        why = _Why()
        real = _resolve_private(text, why=why)
        if real is None:
            raise PermissionError(
                f"Security Violation [{context}]: {text!r} is not on a trusted "
                f"path: {'; '.join(why) or 'a directory on the way is not private'}"
            )
    else:
        real = os.path.realpath(text)
    _reject_tamperable_dir(real, context)
    return real


def _reject_tamperable_dir(raw, context):
    """Refuse a directory a tool reads model data from unless it is a real,
    private directory tree (see :func:`validate_tool_dir`). ``raw`` has already
    passed containment; this adds the physical and ownership checks."""
    if not ENFORCE:
        return

    def _refuse(path, why):
        raise PermissionError(
            f"Security Violation [{context}]: {path!r} {why}; another local user "
            "could plant or swap the model data the tool then parses "
            "(CWE-426/CWE-732)."
        )

    leaf = raw.rstrip("/\\") or raw
    try:
        top = os.lstat(leaf)
    except FileNotFoundError:
        _refuse(raw, "does not exist")
    if stat.S_ISLNK(top.st_mode):
        _refuse(raw, "is a symlink, not the directory it names")
    if _is_junction(top):
        _refuse(raw, "is a junction, not the directory it names")
    if not stat.S_ISDIR(top.st_mode):
        _refuse(raw, "is not a directory")
    # Off POSIX the owner/mode bits do not say who can write and no DACL model
    # is assumed, so ownership is audited on POSIX only; the bounded walk below
    # (planted links or junctions, non-regular entries, size) runs everywhere.
    check_owner = os.name == "posix"
    if check_owner and not _trusted_data_stat(
        top, readonly_mount=not _private_stat(top) and is_readonly_mount(leaf)
    ):
        _refuse(raw, "is group/world-writable or not owned by you or root")
    seen = 0
    for dirpath, dirnames, filenames in os.walk(leaf, followlinks=False):
        for name in dirnames + filenames:
            seen += 1
            if seen > MAX_TOOL_DIR_ENTRIES:
                _refuse(raw, f"holds over {MAX_TOOL_DIR_ENTRIES} entries, too many")
            entry = os.path.join(dirpath, name)
            try:
                st = os.lstat(entry)
            except FileNotFoundError:
                _refuse(entry, "vanished while the directory was being audited")
            if stat.S_ISLNK(st.st_mode):
                _refuse(entry, "is a symlink inside the tool directory")
            if _is_junction(st):
                _refuse(entry, "is a junction inside the tool directory")
            if not (stat.S_ISREG(st.st_mode) or stat.S_ISDIR(st.st_mode)):
                _refuse(entry, "is not a regular file or directory")
            # A hardlinked member aliases an inode that may live outside the roots
            # and realpath cannot see it, only st_nlink can; model directories hold
            # single-linked files, so refuse it as validate_tool_path does (CWE-59).
            if stat.S_ISREG(st.st_mode) and st.st_nlink > 1:
                _refuse(
                    entry,
                    f"is a hardlink (st_nlink={st.st_nlink}) that may alias an "
                    "inode outside the data roots",
                )
            if (
                check_owner
                and not _private_stat(st)
                and not _trusted_data_stat(
                    st,
                    readonly_mount=not (st.st_mode & (stat.S_IWGRP | stat.S_IWOTH))
                    and is_readonly_mount(entry),
                )
            ):
                _refuse(
                    entry,
                    "is group/world-writable or not owned by you or root",
                )


def open_package_resource(
    path, package_root, context="NLTK package data", mode="r", **kwargs
):
    """Open a file that ships INSIDE the installed package.

    Package metadata such as ``VERSION`` lives beside the code, never in an
    NLTK data root, so :func:`validate_path` refuses it and the caller is left
    with a bare ``open``. This is not an exemption from the rule: containment is
    still enforced, just against the package directory instead of the data
    roots, and the same physical checks apply, so a symlink or a non-regular
    file planted at the name is refused.

    *package_root* is itself constrained to the installed NLTK package. Without
    that this helper is a general arbitrary-read primitive: a caller passing
    ``package_root="/"`` could read any file on the machine through it, which
    would hand out exactly the sandbox bypass the rest of this module exists to
    prevent.

    :param path: the file to open, expected to live under *package_root*
    :param package_root: the directory it must stay inside, itself required to
        be within the installed NLTK package
    :param context: label used in the security-violation message
    :raises PermissionError: if *package_root* is outside the installed package,
        if the path escapes it, or if it is not a plain file
    """
    text = _as_path_text(path, context, error=PermissionError)
    _reject_bad_name_syntax(text, context, error=PermissionError)
    root = Path(_as_path_text(package_root, context, error=PermissionError)).resolve()
    # The root is caller-supplied, so bound IT too: this helper opens resources
    # that ship inside NLTK, nothing else.
    installed_package = Path(__file__).resolve().parent
    if not (root == installed_package or root.is_relative_to(installed_package)):
        raise PermissionError(
            f"Security Violation [{context}]: package root {str(root)!r} is "
            f"outside the installed NLTK package {str(installed_package)!r}."
        )
    try:
        target = Path(text).resolve()
    except (OSError, ValueError) as exc:
        raise PermissionError(
            f"Security Violation [{context}]: {text!r} is not resolvable."
        ) from exc
    if not (target == root or target.is_relative_to(root)):
        raise PermissionError(
            f"Security Violation [{context}]: {text!r} escapes the package "
            f"directory {str(root)!r}."
        )
    _reject_aliased_or_special(str(target), context)
    return builtins.open(target, mode, **kwargs)


def _zip_member_is_unsafe(name_str):
    """True if a ZIP member is written somewhere other than where it is validated.

    ``zipfile.ZipFile.extract`` sanitises a member name by *dropping* the drive
    and every empty / ``.`` / ``..`` component while keeping the rest, whereas
    ``Path.resolve`` collapses a ``..`` against its *preceding* component.  For a
    member such as ``a/../b/x`` the two disagree: it is validated as ``<root>/b/x``
    but written to ``<root>/a/b/x``, which can escape through a pre-existing
    symlink at ``<root>/a/b`` that the collapsed validation path never visits.

    The mismatch only ever arises from absolute / drive-qualified / ``..`` members
    -- exactly the shapes a legitimate archive never uses -- so rather than keep
    two different normalizations in sync we reject them outright.  This both
    closes the validate/extract gap and is the proactive block the hardened
    extractor promises (CWE-22 / CWE-59).
    """
    # Normalize every separator zipfile treats as such on this platform to "/".
    normalized = name_str.replace("\\", "/") if os.path.altsep else name_str
    if os.path.splitdrive(name_str)[0] or normalized.startswith("/"):
        return True
    return os.path.pardir in normalized.split("/")


def validate_zip_archive(
    zip_obj_or_path, target_root, specific_member=None, context="ZipAudit"
):
    """Enhanced Zip-Slip protection using Pathlib for cross-platform safety."""
    try:
        target = Path(target_root).resolve()

        def _audit(zf):
            members = (
                [specific_member] if specific_member is not None else zf.namelist()
            )
            # Covers the raw-zipfile branch below, which bypasses ZipFile.__init__'s
            # entry-count guard on purpose (constructing one here would recurse).
            if specific_member is None:
                _member_count_guard()(
                    len(members), getattr(zf, "filename", None) or "<archive>"
                )
                _reject_colliding_members(members, context)
            for name in members:
                name_str = name.filename if hasattr(name, "filename") else str(name)
                if "\0" in name_str:
                    raise ValueError(
                        f"Security Violation [{context}]: NUL byte in ZIP member "
                        f"{name_str!r}"
                    )

                # ``resolve()`` follows symlinks, catching escapes through a
                # pre-existing symlinked subpath. The extra component check
                # rejects absolute / ``..`` members, whose write target diverges
                # from this resolved path (CWE-22 / CWE-59).
                member_path = (target / name_str).resolve()
                if _zip_member_is_unsafe(name_str) or not (
                    member_path == target or member_path.is_relative_to(target)
                ):
                    # the member name comes from the archive, so the exception
                    # text is sanitised for the raise as well as the warning
                    msg = (
                        f"Security Violation [{sanitize_terminal(context)}]: "
                        f"Traversal member '{sanitize_terminal(name_str)}' detected."
                    )
                    if ENFORCE:
                        raise PermissionError(msg)
                    else:
                        warnings.warn(
                            sanitize_terminal(msg), RuntimeWarning, stacklevel=3
                        )

        if isinstance(zip_obj_or_path, zipfile.ZipFile):
            _audit(zip_obj_or_path)
        else:
            # ZipFile here is pathsec's own subclass, not the stdlib one: its
            # __init__ validates the path and applies the member-count guard,
            # and it does NOT call back into this function, so there is no
            # recursion. That makes the archive path checked before it is read.
            with ZipFile(zip_obj_or_path, "r") as zf:
                _audit(zf)
    except (PermissionError, ValueError):
        raise
    except (OSError, zipfile.BadZipFile):
        if ENFORCE:
            raise PermissionError(
                f"Security Violation [{context}]: Zip validation failed"
            )


@lru_cache(maxsize=256)
def _resolve_hostname(hostname):
    """Cached hostname resolution for the early SSRF pre-check.

    Note: the cache alone does NOT prevent DNS rebinding, because the connection
    layer re-resolves the hostname independently. The actual rebinding
    protection is the connect-time IP pinning in ``_SafeHTTPConnection`` /
    ``_SafeHTTPSConnection``.
    """
    try:
        return socket.getaddrinfo(hostname, None, proto=socket.IPPROTO_TCP)
    except (OSError, ValueError):
        return []


# IPv6->IPv4 transition prefixes that have no dedicated stdlib accessor.
_NAT64_WELL_KNOWN = ipaddress.ip_network("64:ff9b::/96")
_IPV4_COMPATIBLE = ipaddress.ip_network("::/96")


def _embedded_ipv4(ip):
    """The embedded IPv4 for IPv6 forms that *are* an IPv4 address, else None.

    Covers IPv4-mapped (``::ffff:0:0/96``), IPv4-compatible (``::/96``) and the
    NAT64 well-known prefix (``64:ff9b::/96``). For these the IPv6 wrapper has no
    independent routable meaning, so the embedded IPv4 is what gets reached.
    """
    if not isinstance(ip, ipaddress.IPv6Address):
        return None
    mapped = ip.ipv4_mapped
    if mapped is not None:
        return mapped
    if ip in _NAT64_WELL_KNOWN or ip in _IPV4_COMPATIBLE:
        return ipaddress.IPv4Address(ip.packed[-4:])
    return None


def _tunneled_ipv4s(ip):
    """IPv4 addresses tunneled by routable IPv6 wrappers (6to4 / Teredo)."""
    if not isinstance(ip, ipaddress.IPv6Address):
        return
    sixtofour = ip.sixtofour
    if sixtofour is not None:
        yield sixtofour
    teredo = ip.teredo
    if teredo is not None:
        yield from teredo  # (Teredo server, Teredo client)


def _ip_is_forbidden(ip):
    """Return True if the SSRF filter must refuse to connect to ``ip``.

    Policy (defense in depth): only *globally routable* addresses are allowed;
    anything that is not global -- loopback, link-local, private, carrier-grade
    NAT (100.64.0.0/10), reserved, unspecified (``0.0.0.0`` / ``::``),
    documentation ranges, etc. -- is forbidden. This generalises the previous
    explicit ``loopback / link-local / multicast / private`` list and is a strict
    superset of it. Multicast is still rejected explicitly because some CPython
    versions classify multicast addresses as ``is_global``.

    IPv6 addresses that embed an IPv4 address are evaluated by that embedded IPv4,
    not by the wrapper: the stdlib classifies the wrappers (IPv4-mapped,
    IPv4-compatible, NAT64 ``64:ff9b::/96``, 6to4 ``2002::/16``, Teredo
    ``2001:0::/32``) as globally routable, so a forbidden internal IPv4 (loopback,
    the link-local cloud-metadata address, ...) could otherwise be smuggled past
    the check and then routed to that IPv4 by a NAT64/6to4/Teredo gateway
    (CWE-918). This extends the previous IPv4-mapped-only unwrap.
    """
    embedded = _embedded_ipv4(ip)
    if embedded is not None:
        ip = embedded
    for tunneled in _tunneled_ipv4s(ip):
        if tunneled.is_multicast or not tunneled.is_global:
            return True
    if isinstance(ip, ipaddress.IPv6Address) and (
        ip.sixtofour is not None or ip.teredo is not None
    ):
        # 6to4 (2002::/16) and Teredo (2001::/32) are transition tunnels whose
        # is_global classification varies across CPython patch levels, so refuse
        # them outright rather than depend on the stdlib. NLTK never fetches over
        # one, and refusing more is safe.
        return True
    return ip.is_multicast or not ip.is_global


def _numeric_ipv4(host):
    """Canonical ``inet_aton`` parse of a numeric IPv4 literal, or None.

    Follows the classic ``inet_aton`` rules: 1 to 4 dot parts, each decimal, a
    ``0x`` hex value, or a leading-zero octal value, with the final part
    absorbing the remaining low-order bytes. glibc and BSD fold these obfuscated
    forms (``2130706433``, ``0x7f000001``, ``127.1``, ``0177.0.0.1``) to their
    real address at resolution time, but the Windows resolver does not, so the
    SSRF guard must canonicalize them itself to refuse loopback on every
    platform (CWE-918).
    """
    if not host:
        return None
    parts = host.split(".")
    if not 1 <= len(parts) <= 4:
        return None
    values = []
    for part in parts:
        if not part:
            return None
        try:
            if part[:2].lower() == "0x":
                value = int(part, 16)
            elif part[0] == "0" and len(part) > 1:
                value = int(part, 8)
            else:
                value = int(part, 10)
        except ValueError:
            return None
        values.append(value)
    for leading in values[:-1]:
        if not 0 <= leading <= 0xFF:
            return None
    last = values[-1]
    if not 0 <= last <= (1 << (8 * (5 - len(values)))) - 1:
        return None
    packed = last
    for index, leading in enumerate(values[:-1]):
        packed |= leading << (8 * (3 - index))
    try:
        return ipaddress.IPv4Address(packed)
    except ipaddress.AddressValueError:
        return None


def validate_network_url(url_input, context="NetworkIO"):
    """Hardened URL validation with SSRF protection."""
    if not url_input or not str(url_input).strip():
        return
    try:
        parsed = urlparse(str(url_input))

        if parsed.scheme == "file":
            file_path = unquote(parsed.path)
            netloc = parsed.netloc

            # Only local file:// URIs are allowed.
            # Reject remote/UNC-style authorities so validation matches actual access.
            if netloc not in ("", "localhost"):
                raise OSError(
                    f"Security Violation [{context}.file_scheme]: "
                    f"Non-local file URI authority not allowed: {netloc!r}"
                )

            # Windows file:// URIs arrive like /C:/path/to/file
            # Convert them to a native absolute path before validation.
            if (
                os.name == "nt"
                and len(file_path) >= 3
                and file_path[0] == "/"
                and file_path[2] == ":"
            ):
                file_path = file_path[1:]

            validate_path(file_path, context=f"{context}.file_scheme")
            return

        if parsed.scheme not in ("http", "https"):
            msg = (
                f"Security Violation [{context}]: Unsupported scheme '{parsed.scheme}'."
            )
            if ENFORCE:
                raise PermissionError(msg)
            else:
                warnings.warn(sanitize_terminal(msg), RuntimeWarning, stacklevel=3)
            return

        host = parsed.hostname or ""

        # Canonicalize obfuscated numeric IPv4 forms ourselves before trusting
        # the resolver: the Windows resolver does not fold decimal/hex/octal
        # inet_aton spellings, so a loopback disguised as 2130706433 would
        # otherwise reach the network there (CWE-918).
        numeric = _numeric_ipv4(host)
        if numeric is not None and _ip_is_forbidden(numeric):
            msg = f"Security Violation [{context}]: SSRF attempt to restricted IP {numeric}"
            if ENFORCE:
                raise PermissionError(msg)
            else:
                warnings.warn(sanitize_terminal(msg), RuntimeWarning, stacklevel=3)
            return

        # Classify an IP-literal host (chiefly a bracketed IPv6 literal such as
        # [::1] or [::ffff:127.0.0.1]) directly, independent of the resolver:
        # getaddrinfo returns nothing for a literal whose address family the
        # host lacks, so relying on the resolve loop below would fail open there
        # (CWE-918). This mirrors the numeric-IPv4 canonicalization above.
        try:
            literal = ipaddress.ip_address(host)
        except ValueError:
            literal = None
        if literal is not None and _ip_is_forbidden(literal):
            msg = f"Security Violation [{context}]: SSRF attempt to restricted IP {literal}"
            if ENFORCE:
                raise PermissionError(msg)
            else:
                warnings.warn(sanitize_terminal(msg), RuntimeWarning, stacklevel=3)
            return

        for result in _resolve_hostname(host):
            ip = ipaddress.ip_address(result[4][0])
            if _ip_is_forbidden(ip):
                msg = f"Security Violation [{context}]: SSRF attempt to restricted IP {ip}"
                if ENFORCE:
                    raise PermissionError(msg)
                else:
                    warnings.warn(sanitize_terminal(msg), RuntimeWarning, stacklevel=3)
    except (PermissionError, ValueError):
        raise
    except Exception:
        if ENFORCE:
            raise


class _ValidatingRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Ensures that every step of a redirect chain is re-validated against SSRF."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_network_url(newurl, context="NetworkRedirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _resolve_and_validate_host(host, port):
    """
    Resolve ``host`` once and SSRF-validate *every* address it resolves to.

    Returns the resolved ``getaddrinfo`` records so the caller can connect to a
    **pinned** numeric address. Because validation and the subsequent connection
    observe the same resolution (the connection is made to the numeric IP, which
    triggers no further name lookup), this closes the DNS-rebinding TOCTOU where
    a hostname resolves to a public IP during validation and to an internal /
    loopback IP during the actual connect.
    """
    try:
        addrinfo = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except (OSError, ValueError):
        return []
    for res in addrinfo:
        try:
            ip = ipaddress.ip_address(res[4][0])
        except ValueError:
            continue
        if _ip_is_forbidden(ip):
            msg = f"Security Violation [pathsec.urlopen]: SSRF attempt to restricted IP {ip}"
            if ENFORCE:
                raise PermissionError(msg)
            warnings.warn(sanitize_terminal(msg), RuntimeWarning, stacklevel=2)
    return addrinfo


def _pinned_connection(host, port, timeout, source_address):
    """Open a socket to ``host``/``port`` over an SSRF-validated, pinned address.

    Every address ``host`` resolves to is validated together, then the socket is
    opened to those **numeric** addresses, so no second (unvalidated) name lookup
    happens at connect time -- this closes the DNS-rebinding TOCTOU.  All
    validated addresses are tried in order, preserving urllib/socket's normal
    dual-stack / multi-A fallback.  If nothing resolves to a validated address we
    fail closed: we never fall back to connecting by the raw hostname, which
    would re-resolve unvalidated and reopen the rebinding hole.
    """
    addrinfo = _resolve_and_validate_host(host, port)
    if not addrinfo:
        # Fail closed: never fall back to connecting by the raw hostname (that
        # would re-resolve unvalidated and reopen the rebinding hole). The host
        # produced no usable address, which is a name-resolution failure, so we
        # surface it as socket.gaierror rather than a bare OSError. gaierror is
        # an OSError subclass, so urllib still wraps it as URLError and the
        # fail-closed contract is unchanged; but callers that legitimately
        # expect a DNS failure -- e.g. obfuscated/decimal-IP hosts that some
        # platforms (Windows) refuse to resolve -- then see the expected
        # gaierror reason instead of an opaque OSError.
        raise socket.gaierror(
            f"pathsec.urlopen: no validated address for host {host!r}; "
            "refusing to connect by unvalidated hostname"
        )
    last_err = None
    for res in addrinfo:
        ip = res[4][0]
        try:
            return socket.create_connection((ip, port), timeout, source_address)
        except OSError as e:
            last_err = e
    raise last_err


class _SafeHTTPConnection(http.client.HTTPConnection):
    """HTTPConnection that resolves, SSRF-validates and pins the address at connect()."""

    def connect(self):
        self.sock = _pinned_connection(
            self.host, self.port, self.timeout, self.source_address
        )


class _SafeHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS variant of :class:`_SafeHTTPConnection`.

    Connects to a validated, pinned IP but keeps SNI / certificate verification
    against the original hostname.
    """

    def connect(self):
        sock = _pinned_connection(
            self.host, self.port, self.timeout, self.source_address
        )
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


class _SafeHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req):
        return self.do_open(_SafeHTTPConnection, req)


class _SafeHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):
        kwargs = {}
        if getattr(self, "_context", None) is not None:
            kwargs["context"] = self._context
        if getattr(self, "_check_hostname", None) is not None:
            kwargs["check_hostname"] = self._check_hostname
        return self.do_open(_SafeHTTPSConnection, req, **kwargs)


def _proxied_fetch_allowed():
    """True only if the operator has explicitly opted into trusting the proxy."""
    if ALLOW_PROXIED_FETCH:
        return True
    return os.environ.get("NLTK_ALLOW_PROXIED_URLOPEN", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _reject_unpinnable_proxied_fetch(url_str):
    """Fail closed on a proxied fetch NLTK cannot SSRF-validate (CWE-918).

    A configured proxy performs the egress, so NLTK can neither pin the
    validated IP nor observe the address the proxy ultimately reaches. Rather
    than reintroduce the DNS-rebinding / internal-routing SSRF that the pinned
    direct path closes, refuse the request unless the operator has asserted the
    proxy is trusted (``ALLOW_PROXIED_FETCH`` / ``NLTK_ALLOW_PROXIED_URLOPEN``).
    """
    if _proxied_fetch_allowed():
        return
    msg = (
        f"Security Violation [pathsec.urlopen]: refusing a proxied fetch of "
        f"{url_str!r}. A configured proxy performs the egress, so NLTK cannot "
        "pin the validated IP and SSRF protection cannot be enforced (CWE-918). "
        "If and only if the proxy is trusted to be SSRF-safe, opt in via "
        "NLTK_ALLOW_PROXIED_URLOPEN=1 or nltk.pathsec.ALLOW_PROXIED_FETCH=True."
    )
    if ENFORCE:
        raise PermissionError(msg)
    warnings.warn(sanitize_terminal(msg), RuntimeWarning, stacklevel=3)


def _env_proxy_carries(url_str):
    """True if an http/https environment proxy would actually carry ``url_str``.

    ``getproxies()`` reports a ``"no"`` key for ``NO_PROXY`` -- a host *exclusion*
    list, not a proxy -- so keying on the real ``http``/``https`` schemes and
    deferring the host decision to ``urllib.request.proxy_bypass`` mirrors what
    urllib actually does. That fixes the false positive where ``NO_PROXY`` alone
    made every fetch look proxied (issue #3748), while keeping the SSRF block
    (GHSA-6ww7) for a genuinely proxied egress: if a proxy would carry the
    request, NLTK cannot pin the validated IP, so it must still refuse.
    """
    proxies = urllib.request.getproxies()
    if "http" not in proxies and "https" not in proxies:
        return False
    host = urlparse(url_str).hostname
    return bool(host) and not urllib.request.proxy_bypass(host)


def urlopen(url, *args, **kwargs):
    """
    Secure wrapper for urllib.request.urlopen with redirect validation.
    Inherits NLTK proxy settings, but intentionally ignores other custom
    global handlers to strictly enforce the security sandbox.
    """
    url_str = url.full_url if hasattr(url, "full_url") else str(url)
    validate_network_url(url_str, context="pathsec.urlopen")

    # Start with our security-enforcing redirect handler
    handlers = [_ValidatingRedirectHandler()]

    # Safely inherit proxy settings without reusing handler instances
    # (Reusing instances overwrites their .parent, breaking the global opener)
    proxied = False
    has_proxy_handler = False
    if urllib.request._opener is not None:
        for handler in urllib.request._opener.handlers:
            if isinstance(handler, urllib.request.ProxyHandler):
                has_proxy_handler = True
                # Copy the dictionary to prevent shared mutable state
                isolated_proxies = dict(handler.proxies) if handler.proxies else {}
                if isolated_proxies:
                    proxied = True
                handlers.append(urllib.request.ProxyHandler(isolated_proxies))
            elif isinstance(handler, urllib.request.ProxyBasicAuthHandler):
                handlers.append(urllib.request.ProxyBasicAuthHandler(handler.passwd))
            elif isinstance(handler, urllib.request.ProxyDigestAuthHandler):
                handlers.append(urllib.request.ProxyDigestAuthHandler(handler.passwd))

    # If the caller configured no ProxyHandler at all, environment proxies still
    # apply: build_opener() would install a default ProxyHandler from
    # getproxies(). Treat that as proxied too -- but only when a proxy would
    # actually carry *this* URL, so NO_PROXY alone does not falsely block every
    # fetch (issue #3748). When it is genuinely proxied, the proxy is the egress
    # that resolves names and performs the CONNECT tunnel; the connect-time
    # pinning handlers cannot tunnel and would break proxied HTTPS.
    if not proxied and not has_proxy_handler and _env_proxy_carries(url_str):
        proxied = True

    if not proxied:
        # No proxy in effect: NLTK makes the connection itself, so pin the
        # validated IP (a rebinding hostname cannot be re-resolved to an internal
        # address at connect time). Add an explicit empty ProxyHandler so
        # build_opener() does not silently re-enable environment proxies, which
        # the pinning handlers cannot tunnel through.
        if not has_proxy_handler:
            handlers.append(urllib.request.ProxyHandler({}))
        handlers.append(_SafeHTTPHandler())
        handlers.append(_SafeHTTPSHandler())
    else:
        # Proxied: the proxy resolves the name and performs the egress, so the
        # earlier validate_network_url() only reflects NLTK's *local* view of the
        # host, not what the proxy actually reaches. A rebinding name or a proxy
        # with an internal network view re-opens SSRF (CWE-918, GHSA-6ww7). We
        # cannot pin through a proxy, so fail closed unless the operator has
        # asserted the proxy is trusted.
        _reject_unpinnable_proxied_fetch(url_str)

    opener = urllib.request.build_opener(*handlers)
    return opener.open(url, *args, **kwargs)


def _is_readonly_mode(mode):
    """True for a plain read mode with no create/write/append/update intent."""
    return set(mode) <= set("rbt") and "r" in mode


def _fd_realpath(fd):
    """The kernel's real path for an open descriptor, or ``None`` if unavailable.

    This reflects the inode actually opened, so validating it is race-free: no
    path re-resolution (which an attacker could win) is involved.
    """
    if sys.platform == "darwin":
        try:
            import fcntl

            f_getpath = 50  # <sys/fcntl.h> F_GETPATH
            buf = fcntl.fcntl(fd, f_getpath, b"\x00" * 1024)
            return os.fsdecode(buf.split(b"\x00", 1)[0])
        except (OSError, ValueError):
            return None
    try:  # Linux and other /proc systems
        return os.readlink(f"/proc/self/fd/{fd}")
    except OSError:
        return None


def _os_open_flags(mode):
    """Translate a :func:`builtins.open` *mode* string into ``os.open()`` flags.

    Mirrors the read/write/create/append/truncate intent of *mode* so the
    hardened opener can add ``O_NOFOLLOW`` on top of exactly what the caller
    asked for. POSIX only.
    """
    chars = set(mode)
    if "x" in chars:
        creat = os.O_CREAT | os.O_EXCL
    elif "w" in chars:
        creat = os.O_CREAT | os.O_TRUNC
    elif "a" in chars:
        creat = os.O_CREAT | os.O_APPEND
    else:  # "r" -- open existing, no create
        creat = 0
    if "+" in chars:
        access = os.O_RDWR
    elif chars & {"w", "a", "x"}:
        access = os.O_WRONLY
    else:
        access = os.O_RDONLY
    return access | creat


def _is_special_file(st):
    """True for a FIFO, socket or device inode: never data, and a FIFO blocks."""
    mode = st.st_mode
    return (
        stat.S_ISFIFO(mode)
        or stat.S_ISSOCK(mode)
        or stat.S_ISCHR(mode)
        or stat.S_ISBLK(mode)
    )


def _reject_link_or_special_by_name(raw_path, context):
    """The hardened open's inode policy, checked by name for non-POSIX opens.

    Without ``O_NOFOLLOW`` the fallback open would follow a symlink planted at
    the final component, read or write through a hardlink to an outside inode,
    or open a device such as ``NUL``. ``lstat`` sees the link itself, so each of
    those is refused before the open; a name that does not exist yet (an output
    file about to be created) has nothing to check.
    """
    try:
        st = os.lstat(raw_path)
    except OSError:
        return
    if stat.S_ISLNK(st.st_mode):
        raise PermissionError(
            f"Security Violation [{context}]: refusing to follow a symlink at "
            f"{raw_path!r} (CWE-59)"
        )
    if _is_special_file(st):
        raise PermissionError(
            f"Security Violation [{context}]: {raw_path!r} is a FIFO, socket or "
            "device, not data; refusing to open it"
        )
    if stat.S_ISREG(st.st_mode) and st.st_nlink > 1:
        raise PermissionError(
            f"Security Violation [{context}]: refusing multiply-linked file "
            f"{raw_path!r} (st_nlink={st.st_nlink}); a hardlink can point at an "
            "outside-root inode (CWE-59)"
        )


def _hardened_open(raw_path, mode, context, required_root, **kwargs):
    """Open ``raw_path`` for read *or* write, closing the symlink-swap TOCTOU and
    the hardlink escape that a path-only ``validate_path`` cannot.

    1. Open ``raw_path`` with ``O_NOFOLLOW`` so its final component is never
       followed as a symlink. Unlike opening a re-resolved path, this is atomic:
       the kernel either opens the real inode at that path or fails, so a symlink
       swapped in after the caller's ``validate_path`` cannot redirect the open
       (TOCTOU). On the write side this stops an attacker who plants/swaps
       ``<root>/pkg`` -> ``/etc/...`` between the check and a ``retrieve()`` /
       model write from redirecting the write outside the root -- the symmetric
       counterpart of the read-side content leak (CWE-59, GHSA-f794 class).
       Corpora/data files are never symlinks, so refusing a final-component
       symlink outright is fail-closed.
    2. ``fstat`` the descriptor and refuse ``st_nlink > 1``: a hardlink is another
       name for the same inode with no symlink to resolve, so an in-root hardlink
       to an outside inode would otherwise be read or written through.
    3. Re-validate the *opened descriptor's* real path (from the kernel, not by
       re-resolving the string) so a swapped intermediate directory symlink that
       redirected the open to an outside inode is still caught.

    A newly created file is given ``0600`` permissions so a write into a shared
    temp dir is not left group-/world-readable (CWE-377/378). POSIX only;
    callers fall back to :func:`builtins.open` elsewhere.
    """
    flags = (
        _os_open_flags(mode)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    # Defer O_TRUNC until after the hardlink/realpath checks: truncating at open
    # time would zero a hardlinked outside-root target before st_nlink refuses it.
    truncate_after = bool(flags & os.O_TRUNC)
    flags &= ~os.O_TRUNC
    try:
        # 0o600 is only consulted when O_CREAT is in flags (write/append/x modes).
        # O_NONBLOCK keeps a planted FIFO from blocking the open until a peer
        # appears; it is cleared again below once the inode is known to be a file.
        fd = os.open(raw_path, flags, 0o600)
    except OSError as e:
        if e.errno in (errno.ELOOP, errno.EMLINK):
            raise PermissionError(
                f"Security Violation [pathsec.open]: refusing to follow a symlink "
                f"at open time for {raw_path!r} (TOCTOU guard, CWE-59)"
            ) from e
        if e.errno in _REFUSING_ERRNOS:
            raise PermissionError(
                f"Security Violation [pathsec.open]: {raw_path!r} is a socket or "
                "other special file, not data; refusing to open it"
            ) from e
        raise
    try:
        st = os.fstat(fd)
        if _is_special_file(st):
            raise PermissionError(
                f"Security Violation [pathsec.open]: {raw_path!r} is a FIFO, socket "
                "or device, not data; reading it could block forever or reach a "
                "device (CWE-59)"
            )
        if hasattr(os, "O_NONBLOCK"):
            import fcntl

            fcntl.fcntl(
                fd, fcntl.F_SETFL, fcntl.fcntl(fd, fcntl.F_GETFL) & ~os.O_NONBLOCK
            )
        if st.st_nlink > 1:
            raise PermissionError(
                f"Security Violation [pathsec.open]: refusing multiply-linked file "
                f"{raw_path!r} (st_nlink={st.st_nlink}); a hardlink can point at an "
                "outside-root inode (CWE-59)"
            )
        # Validate what was actually opened (race-free: the fd is pinned). Falls
        # back to the resolved string only if the kernel path is unavailable.
        actual = _fd_realpath(fd)
        validate_path(
            actual if actual is not None else os.path.realpath(raw_path),
            context=context,
            required_root=required_root,
        )
        # Safe now: the fd is confirmed single-linked and inside the root.
        if truncate_after:
            os.ftruncate(fd, 0)
    except BaseException:
        os.close(fd)
        raise
    try:
        return os.fdopen(fd, mode, **kwargs)
    except BaseException:
        # os.open() accepts some mode strings that os.fdopen() rejects (e.g. an
        # empty or malformed mode); without this the descriptor would leak and
        # repeated calls could exhaust the fd table (DoS).
        os.close(fd)
        raise


# Back-compat alias: the opener now handles write modes too, but external
# callers/tests may still import the original read-only name.
_hardened_read_open = _hardened_open


def open(file, mode="r", *, context="pathsec.open", required_root=None, **kwargs):
    """Secure wrapper for builtins.open."""
    # 1. Allow file descriptors (integers) to pass through, matching original logic
    if isinstance(file, int):
        validate_path(file, context=context, required_root=required_root)
        return builtins.open(file, mode=mode, **kwargs)

    # 2a. NLTK PathPointer objects (e.g. FileSystemPathPointer, which is a str
    # subclass) expose a string ``.path``; normalise to that exact string so the
    # strict primitive check below accepts it, matching validate_path's handling.
    if type(file) not in (str, bytes) and isinstance(
        getattr(file, "path", None), (str, bytes)
    ):
        # A non-str object that also answers __fspath__ with a different name
        # would be opened here on .path and elsewhere on __fspath__; refuse it.
        if not isinstance(file, str) and hasattr(file, "__fspath__"):
            _exact_path_text(file, context)
        file = file.path

    # 2. Force extraction of the real path from PathLike objects
    try:
        raw_path = os.fspath(file)
    except TypeError:
        raise TypeError("Path must be a string, bytes, or os.PathLike") from None

    # 3. Strict primitive enforcement against type manipulation
    if type(raw_path) not in (str, bytes):
        raise TypeError(
            f"Strict security policy: Path must resolve to exact str or bytes, not '{type(raw_path).__name__}'"
        )

    if type(raw_path) is bytes:
        raw_path = os.fsdecode(raw_path)

    # 4. Execution Substitution: validate and open the pure primitive, discarding the original object
    validate_path(raw_path, context=context, required_root=required_root)
    # 5. Under enforcement on POSIX, additionally close the validate-then-open
    # symlink TOCTOU and the hardlink escape that a path-based check cannot see.
    # This now covers read *and* write/append/update modes: the write side is the
    # symmetric counterpart of the read-side leak -- a symlink swapped in at the
    # destination after validate_path would otherwise let a retrieve()/model write
    # land outside the root (CWE-59). Non-POSIX keeps the plain open.
    if ENFORCE and os.name == "posix":
        # The hardened path owns this open entirely: it raises PermissionError /
        # ValueError on a security violation and the usual OSError (e.g.
        # FileNotFoundError) on a genuine open failure. We must NOT fall back to
        # builtins.open on OSError -- retrying the raw path would follow a symlink
        # the hardened open deliberately refused, reopening the TOCTOU leak.
        return _hardened_open(raw_path, mode, context, required_root, **kwargs)
    if ENFORCE:
        # No O_NOFOLLOW off POSIX: apply the same inode policy by name, so a
        # planted link or device is refused there too (not race-free, but never
        # weaker than a plain open that follows it).
        _reject_link_or_special_by_name(raw_path, context)
    return builtins.open(raw_path, mode=mode, **kwargs)


def _decompression_guards():
    # Deferred to break the nltk.data <-> nltk.pathsec import cycle (data owns the
    # public MAX_UNZIP_* policy); runs once both modules are fully loaded.
    from nltk.data import (
        _bounded_stream_read,
        _check_decompression_bomb,
        _reject_decompression_total,
    )

    return _check_decompression_bomb, _bounded_stream_read, _reject_decompression_total


def _member_count_guard():
    """Deferred import of the central-directory-bomb check (see above)."""
    from nltk.data import _check_zip_member_count

    return _check_zip_member_count


def _total_size_guard():
    """Deferred import of the aggregate-decompression-bomb check (see above)."""
    from nltk.data import _check_zip_total_size

    return _check_zip_total_size


class _BoundedZipExtFile(io.RawIOBase):
    """Wraps zipfile's streaming member reader and refuses a decompression bomb
    (CWE-409) as the member is consumed: it accumulates the ACTUAL decompressed
    bytes and applies nltk's ratio/size policy on every read, so streaming and
    partial reads keep working (unlike buffering the whole member into memory)
    while an over-expanding member is cut off mid-stream before it can exhaust RAM.

    All reads funnel through :meth:`readinto`; wrap this in an ``io.BufferedReader``
    to get ``read``/``readline``/``peek``/iteration, every one of them bounded.
    """

    def __init__(self, raw, compress_size, name, reject):
        self._raw = raw
        self._compress_size = compress_size
        self._name = name
        self._reject = reject
        self._total = 0

    def readable(self):
        return True

    def readinto(self, b):
        n = self._raw.readinto(b)
        if n:
            self._total += n
            self._reject(self._total, self._compress_size, self._name, "zip")
        return n

    def close(self):
        try:
            raw = getattr(self, "_raw", None)
            if raw is not None:
                self._raw = None
                raw.close()
        finally:
            super().close()


class ZipFile(zipfile.ZipFile):
    """Secure wrapper for zipfile.ZipFile."""

    def __init__(self, file, *args, **kwargs):
        # zipfile.ZipFile also accepts file-like objects (e.g., io.BytesIO).
        # We only strictly normalize and validate path-like objects.
        if isinstance(file, (str, bytes, os.PathLike)):
            try:
                raw_path = os.fspath(file)
            except TypeError:
                raise TypeError(
                    "Path must be a string, bytes, or os.PathLike"
                ) from None

            if type(raw_path) not in (str, bytes):
                raise TypeError(
                    f"Strict security policy: Path must resolve to exact str or bytes, not '{type(raw_path).__name__}'"
                )

            if type(raw_path) is bytes:
                raw_path = os.fsdecode(raw_path)

            validate_path(raw_path, context="pathsec.ZipFile")
            file_to_open = raw_path
        else:
            file_to_open = file

        super().__init__(file_to_open, *args, **kwargs)
        # Refuse a central-directory bomb here, the earliest point the entry count
        # is known, so no consumer pays to list, validate or extract its members.
        if getattr(self, "mode", "r") == "r":
            archive_name = getattr(self, "filename", None) or "<archive>"
            _member_count_guard()(len(self.filelist), archive_name)
            _total_size_guard()(self.filelist, archive_name)

    def extract(self, member, path=None, pwd=None):
        validate_zip_archive(self, path or os.getcwd(), specific_member=member)
        # A caller extracting member by member (the downloader does) never
        # reaches extractall's archive-wide collision check, so run it here,
        # once per archive state.
        if getattr(self, "_collisions_checked", None) != len(self.filelist):
            _reject_colliding_members(self.filelist, "pathsec.ZipFile")
            self._collisions_checked = len(self.filelist)
        self._extract_root = os.path.abspath(path or os.getcwd())
        return super().extract(member, path, pwd)

    def extractall(self, path=None, members=None, pwd=None):
        validate_zip_archive(self, path or os.getcwd())
        self._extract_root = os.path.abspath(path or os.getcwd())
        super().extractall(path, members, pwd)

    def _extract_member(self, member, targetpath, pwd):
        """Write each member by walking its path with O_NOFOLLOW at every step.

        validate_zip_archive resolves each member and refuses one that escapes,
        but between that resolution and the write there is a TOCTOU window: a
        local attacker who can write inside the extraction root can swap a
        DIRECTORY component for a symlink pointing outside, and the stdlib
        extractor's plain ``open(targetpath, "wb")`` follows it. O_NOFOLLOW on the
        leaf alone does not help, since it only guards the final component.

        So the target is opened relative to the extraction root by walking each
        component with ``openat(dir_fd, name, O_NOFOLLOW | O_DIRECTORY)``: a
        symlink swapped in at any component fails with ELOOP instead of being
        followed, and the leaf is created with O_EXCL so a raced or pre-planted
        file/symlink at the target is refused too. On a platform without dir_fd
        support this falls back to the stdlib extractor.
        """
        # extract()/extractall() pass member NAMES (strings); resolve to a
        # ZipInfo so the hardened walk below (and its hardlink guard) engages
        # instead of silently falling back to the stdlib extractor (CWE-59).
        if not isinstance(member, zipfile.ZipInfo):
            try:
                member = self.getinfo(member)
            except KeyError:
                return super()._extract_member(member, targetpath, pwd)

        # Directory members take the same walk: the stdlib's makedirs/mkdir
        # would follow a component swapped for a symlink after validation.
        if (
            getattr(member, "filename", None) is None
            or os.open not in os.supports_dir_fd
            or not getattr(os, "O_NOFOLLOW", 0)
        ):
            return super()._extract_member(member, targetpath, pwd)

        # extract()/extractall() pass the extraction BASE dir as targetpath and
        # set _extract_root; the member's own arcname is the archive-relative
        # path to write. When called directly, targetpath is the full path.
        root = getattr(self, "_extract_root", None)
        if root is not None:
            name = member.filename.replace("\\", "/")
            parts = [p for p in name.split("/") if p not in ("", os.curdir)]
        else:
            root = os.path.dirname(os.path.abspath(targetpath))
            rel = os.path.relpath(os.path.abspath(targetpath), root)
            parts = [p for p in rel.split(os.sep) if p not in ("", os.curdir)]
        if not parts and member.is_dir():
            # "./" names the extraction base itself; the stdlib creates it.
            os.makedirs(root, exist_ok=True)
            return root
        if not parts or os.pardir in parts:
            raise PermissionError(
                f"Security Violation [pathsec.ZipFile]: refusing member path "
                f"{member.filename!r}"
            )
        if member.is_dir():
            dirs, leaf = parts, None
        else:
            *dirs, leaf = parts
        written = os.path.join(root, *parts)

        # Open the member first, as the stdlib does: a bomb, a bad password or
        # an unsupported method is then refused before any file exists.
        source = None if leaf is None else self.open(member, pwd=pwd)
        try:
            # The extraction base (the trusted destination) may not exist yet;
            # the stdlib extractor makedirs it, so create it before dir_fd.
            os.makedirs(root, exist_ok=True)
            dir_fd = os.open(root, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                for component in dirs:
                    try:
                        os.mkdir(component, 0o755, dir_fd=dir_fd)
                    except FileExistsError:
                        pass
                    nxt = os.open(
                        component,
                        os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_DIRECTORY", 0),
                        dir_fd=dir_fd,
                    )
                    os.close(dir_fd)
                    dir_fd = nxt
                if leaf is not None:
                    self._write_leaf(leaf, dir_fd, source)
            finally:
                os.close(dir_fd)
        finally:
            if source is not None:
                source.close()
        return written

    @staticmethod
    def _write_leaf(leaf, dir_fd, source):
        """Create *leaf* under *dir_fd* with O_EXCL | O_NOFOLLOW and copy
        *source* into it; a copy that fails removes the file it created."""
        import shutil as _shutil

        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        try:
            leaf_fd = os.open(leaf, flags, 0o644, dir_fd=dir_fd)
        except FileExistsError:
            info = os.lstat(leaf, dir_fd=dir_fd)
            if not stat.S_ISREG(info.st_mode):
                raise PermissionError(
                    f"Security Violation [pathsec.ZipFile]: refusing to "
                    f"extract onto non-regular file {leaf!r}"
                )
            if info.st_nlink > 1:
                raise PermissionError(
                    f"Security Violation [pathsec.ZipFile]: refusing "
                    f"multiply-linked file {leaf!r} (st_nlink="
                    f"{info.st_nlink}); a hardlink may alias an "
                    "outside-root inode (CWE-59)"
                )
            # Confirmed regular and single-linked: unlink then re-create
            # with O_EXCL so re-extraction replaces the entry instead of
            # truncating through a swapped-in alias.
            os.unlink(leaf, dir_fd=dir_fd)
            leaf_fd = os.open(leaf, flags, 0o644, dir_fd=dir_fd)
        with os.fdopen(leaf_fd, "wb") as sink:
            try:
                _shutil.copyfileobj(source, sink)
            except BaseException:
                # Remove the partial file, but only while the name is still the
                # inode created above: never unlink something swapped in.
                try:
                    if os.path.samestat(
                        os.fstat(sink.fileno()), os.lstat(leaf, dir_fd=dir_fd)
                    ):
                        os.unlink(leaf, dir_fd=dir_fd)
                except OSError:
                    pass
                raise

    def read(self, name, pwd=None):
        # Not the raw one-shot super().read() (bounded only by the attacker-declared
        # size): stream it and cap the ACTUAL bytes produced (CWE-409).
        _check_decompression_bomb, _bounded_stream_read, _ = _decompression_guards()
        info = name if isinstance(name, zipfile.ZipInfo) else self.getinfo(name)
        _check_decompression_bomb(info)  # cheap declared-size early reject
        with super().open(info, mode="r", pwd=pwd) as raw:
            return _bounded_stream_read(raw, info.compress_size, info.filename)

    def open(self, name, mode="r", pwd=None, *, force_zip64=False):
        # Write mode has no member to decompress; only reads are bounded.
        if mode != "r":
            return super().open(name, mode, pwd, force_zip64=force_zip64)
        # Preserve zipfile.open()'s streaming/partial-read contract: hand back a bounded
        # reader that caps the ACTUAL bytes and cuts off an over-expanding member (CWE-409).
        _check_decompression_bomb, _, _reject = _decompression_guards()
        info = name if isinstance(name, zipfile.ZipInfo) else self.getinfo(name)
        _check_decompression_bomb(info)
        raw = super().open(info, mode="r", pwd=pwd, force_zip64=force_zip64)
        try:
            return io.BufferedReader(
                _BoundedZipExtFile(raw, info.compress_size, info.filename, _reject)
            )
        except BaseException:
            raw.close()
            raise


# ---------------------------------------------------------------------------
# Contained file operations: directories NLTK writes into, names it removes or
# renames, descriptors it pins across a library's own open-by-name.
# ---------------------------------------------------------------------------


def _checked_path_text(value, context):
    """The one str the contained-operation helpers act on for *value*: a
    two-faced path object (``.path`` naming one file, ``__fspath__`` another)
    is refused as :func:`validate_path` refuses it, and a non-path or bytes
    value is handled as :func:`_as_path_text` handles it. ``__fspath__`` is
    read exactly once. The helpers then apply the tool-path syntax guard and
    :func:`validate_path`, so a caller must hand them a canonical name: one
    NLTK derived under a Windows temp dir can carry an 8.3 alias (RUNNER~1),
    which the guard refuses, so the deriving code resolves its directory
    first (see ``nltk.downloader._canonical_dir``).
    """
    if not isinstance(value, (str, bytes)) and hasattr(value, "__fspath__"):
        return _as_path_text(
            _exact_path_text(value, context), context, error=PermissionError
        )
    return _as_path_text(value, context, error=PermissionError)


def _shared_ancestor_problem(directory):
    """Why *directory* or an ancestor would let another account swap a name:
    the directory itself must be private; an ancestor may also be a sticky
    shared directory (its entries can only be renamed by their owners)."""
    problem = _private_dir_problem(directory)
    if problem is not None:
        return (
            f"{problem}; a directory writable by another account lets a name in "
            "it be swapped between the check and the open"
        )
    current = directory
    while True:
        above = os.path.dirname(current)
        if above == current:
            return None
        if _private_dir_problem(above) is not None:
            if not os.lstat(above).st_mode & stat.S_ISVTX:
                return (
                    f"ancestor {above!r} is writable by another account and not "
                    "sticky, so the directory could be renamed away"
                )
        current = above


def validate_private_dir(directory, context="pathsec.validate_private_dir"):
    """Refuse a directory that another account could write into or rename.

    Anything NLTK opens by name after a check (a dbm store, a sqlite database
    and their sidecars) is only as safe as its directory: a writable one lets
    another local account swap the name between the check and the open
    (CWE-367). POSIX only; the per-user profile stands in on Windows.
    """
    text = _checked_path_text(directory, context)
    _reject_bad_name_syntax(text, context, error=PermissionError)
    validate_path(text, context=context)
    if os.name != "posix":
        return os.path.realpath(text)
    real = os.path.realpath(text)
    problem = _shared_ancestor_problem(real)
    if problem is not None:
        raise PermissionError(f"Security Violation [{context}]: {problem}")
    return real


def validate_name_fragment(fragment, what="name fragment"):
    """Refuse *fragment* unless it is a plain piece of a filename: a prefix or
    suffix is concatenated onto a directory, so a separator, NUL or ``..`` in it
    would place the result outside that directory (CWE-22)."""
    if (
        not isinstance(fragment, str)
        or not fragment
        or "\x00" in fragment
        or "/" in fragment
        or "\\" in fragment
        or os.sep in fragment
        or (os.altsep and os.altsep in fragment)
        or fragment in (".", "..")
    ):
        raise ValueError(
            f"Invalid {what} {fragment!r}: a filename fragment, not a path "
            "(no separators, NUL or '..')"
        )
    return fragment


def make_private_dir(parent, prefix="nltk_", context="pathsec.make_private_dir"):
    """Create a fresh mode 0700 directory with an unpredictable name under
    *parent*, which must be a private directory inside an allowed root.

    This is where NLTK writes a file set before renaming it into place, so no
    other account may be able to plant a name in it.
    """
    validate_name_fragment(prefix, what="directory prefix")
    real = validate_private_dir(parent, context=context)
    made = tempfile.mkdtemp(prefix=prefix, dir=real)
    try:
        validate_path(made, context=context)
    except BaseException:
        os.rmdir(made)
        raise
    return made


def unlink(path, context="pathsec.unlink"):
    """Remove the name *path* inside an allowed root without following it: a
    link is removed as a link, a directory is refused, a missing name is fine."""
    text = _checked_path_text(path, context)
    _reject_bad_name_syntax(text, context, error=PermissionError)
    validate_path(os.path.dirname(os.path.abspath(text)) or os.curdir, context=context)
    try:
        st = os.lstat(text)
    except FileNotFoundError:
        return
    if stat.S_ISDIR(st.st_mode):
        raise PermissionError(
            f"Security Violation [{context}]: {text!r} is a directory, not a name to unlink"
        )
    os.unlink(text)


def replace(src, dst, context="pathsec.replace"):
    """Rename the plain file *src* onto *dst*, both inside allowed roots.

    A rename replaces whatever is at *dst* and never follows it, so a link
    planted there is overwritten rather than written through (CWE-59). *src*
    must be a single-linked regular file, and *dst* is checked by inode after.
    """
    s_text = _checked_path_text(src, context)
    _reject_bad_name_syntax(s_text, context, error=PermissionError)
    d_text = _checked_path_text(dst, context)
    _reject_bad_name_syntax(d_text, context, error=PermissionError)
    validate_path(s_text, context=context)
    validate_path(
        os.path.dirname(os.path.abspath(d_text)) or os.curdir, context=context
    )
    st = os.lstat(s_text)
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        raise PermissionError(
            f"Security Violation [{context}]: {s_text!r} is not a single-linked "
            "regular file"
        )
    os.replace(s_text, d_text)
    after = os.lstat(d_text)
    if not stat.S_ISREG(after.st_mode) or (after.st_dev, after.st_ino) != (
        st.st_dev,
        st.st_ino,
    ):
        raise PermissionError(
            f"Security Violation [{context}]: {d_text!r} was swapped while it was installed"
        )


def remove_tree(path, context="pathsec.remove_tree", ignore_errors=False):
    """Remove the directory *path* and its contents, inside an allowed root,
    without following any link: a link planted inside is removed as a link, so
    a deletion can never be redirected outside the tree (CWE-59).

    Where :func:`shutil.rmtree` is descriptor based (``avoids_symlink_attacks``)
    it does the removal, so a subdirectory swapped for a link between the
    listing and the descent is not followed either; elsewhere the tree is
    walked bottom-up by name without following links. *ignore_errors* keeps a
    cleanup from masking the error it runs after: removal failures are
    swallowed, the security refusals above never are.
    """
    text = _checked_path_text(path, context)
    _reject_bad_name_syntax(text, context, error=PermissionError)
    validate_path(text, context=context)
    st = os.lstat(text)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise PermissionError(
            f"Security Violation [{context}]: {text!r} is not a directory to remove"
        )
    if shutil.rmtree.avoids_symlink_attacks:
        shutil.rmtree(text, ignore_errors=ignore_errors)
        return

    def _remove(op, target):
        try:
            op(target)
        except OSError:
            if not ignore_errors:
                raise

    for root, dirs, files in os.walk(text, topdown=False, followlinks=False):
        for name in files:
            _remove(os.unlink, os.path.join(root, name))
        for name in dirs:
            entry = os.path.join(root, name)
            _remove(os.unlink if os.path.islink(entry) else os.rmdir, entry)
    _remove(os.rmdir, text)


def ensure_private_dir(path, mode=0o700, context="pathsec.ensure_private_dir"):
    """Create the caller-named directory *path* inside an allowed root if it
    is missing (with *mode*, whatever the umask) and refuse it unless it is
    private: owned by this account or root, no group or world write bit, and
    every ancestor private or sticky (:func:`validate_private_dir`). For
    output a caller names, where :func:`make_private_dir` (an unpredictable
    name) does not apply. Returns the resolved path."""
    text = _checked_path_text(path, context)
    _reject_bad_name_syntax(text, context, error=PermissionError)
    validate_path(text, context=context)
    if not os.path.isdir(text):
        try:
            os.mkdir(text, mode)
        except FileExistsError:
            # something else stands at the name: a file is reported as the
            # name clash it is, a directory raced in is judged below
            if not os.path.isdir(text):
                raise
    return validate_private_dir(text, context=context)


def pin_files(names, context="pathsec.pin_files"):
    """Open every existing name in *names* through :func:`open` and keep the
    handles, so that after a library has reopened the names itself,
    :func:`verify_pinned` can prove it saw the same inodes.

    Each open uses ``O_NOFOLLOW`` and refuses a multiply-linked file (CWE-59).
    Nothing is created. Returns ``{name: handle}`` for the names that exist;
    close them with :func:`release`.
    """
    pins = {}
    for name in names:
        try:
            # the module's own hardened open, defined above, not the builtin
            pins[name] = open(
                name, "rb", context=context
            )  # sandboxed-open ok: pathsec.open
        except FileNotFoundError:
            continue
        except BaseException:
            release(pins)
            raise
    return pins


def release(pins):
    """Close the handles :func:`pin_files` returned."""
    for handle in pins.values():
        handle.close()


def verify_pinned(pins, names, context="pathsec.verify_pinned"):
    """After a library opened *names* by path, every name that exists must be
    the regular file pinned before, or a fresh single-linked regular file the
    library created; anything else was swapped in between (CWE-367). Closes
    the pins."""
    try:
        for name in names:
            try:
                st = os.lstat(name)
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(st.st_mode):
                raise PermissionError(
                    f"Security Violation [{context}]: {name!r} is no longer a regular file"
                )
            if name in pins:
                pinned = os.fstat(pins[name].fileno())
                if (st.st_dev, st.st_ino) != (pinned.st_dev, pinned.st_ino):
                    raise PermissionError(
                        f"Security Violation [{context}]: {name!r} was swapped "
                        "between the check and the open"
                    )
            elif st.st_nlink > 1:
                raise PermissionError(
                    f"Security Violation [{context}]: {name!r} is a hardlink"
                )
    finally:
        release(pins)


#: The sidecar names sqlite may create or reopen beside a database.
SQLITE_SIDECARS = ("-journal", "-wal", "-shm")


def sqlite_names(path):
    """The database at *path* and every sidecar name sqlite may reopen beside
    it, the names a check of the database has to cover."""
    return [path + suffix for suffix in ("",) + SQLITE_SIDECARS]


#: Ceiling on the virtual-machine steps one statement may run on a connection
#: from the sqlite connectors below, so a planted database cannot hang or
#: amplify (CWE-400); the heaviest real PanLex Lite query runs about 200k.
MAX_SQLITE_STEPS = 20_000_000
_SQLITE_STEP_GRAIN = 1000


def _sqlite_budget_classes():
    """The connection and cursor classes that count the steps of every
    statement and interrupt one past :data:`MAX_SQLITE_STEPS`, built once."""
    import sqlite3

    cached = getattr(_sqlite_budget_classes, "classes", None)
    if cached is not None:
        return cached

    class BudgetCursor(sqlite3.Cursor):
        def _run(self, method, *args):
            try:
                return method(self, *args)
            except sqlite3.OperationalError:
                if self.connection._exceeded:
                    raise PermissionError(
                        f"Security Violation [{self.connection._context}]: "
                        f"statement exceeded MAX_SQLITE_STEPS ({MAX_SQLITE_STEPS}) "
                        "virtual-machine steps; the database is refused as a "
                        "resource bomb"
                    ) from None
                raise

        def execute(self, *args):
            self.connection._steps = 0
            self.connection._exceeded = False
            return self._run(sqlite3.Cursor.execute, *args)

        def executemany(self, *args):
            self.connection._steps = 0
            self.connection._exceeded = False
            return self._run(sqlite3.Cursor.executemany, *args)

        def executescript(self, *args):
            self.connection._steps = 0
            self.connection._exceeded = False
            return self._run(sqlite3.Cursor.executescript, *args)

        def fetchone(self):
            return self._run(sqlite3.Cursor.fetchone)

        def fetchmany(self, *args):
            return self._run(sqlite3.Cursor.fetchmany, *args)

        def fetchall(self):
            return self._run(sqlite3.Cursor.fetchall)

        def __next__(self):
            return self._run(sqlite3.Cursor.__next__)

    class BudgetConnection(sqlite3.Connection):
        _steps = 0
        _exceeded = False
        _context = "pathsec.connect_sqlite_read_only"

        def cursor(self, factory=None):
            return sqlite3.Connection.cursor(self, factory or BudgetCursor)

        # Python 3.11+ runs Connection.execute* on a plain cursor; route them
        # through the counting cursor so every statement is budgeted.
        def execute(self, *args):
            return self.cursor().execute(*args)

        def executemany(self, *args):
            return self.cursor().executemany(*args)

        def executescript(self, *args):
            return self.cursor().executescript(*args)

        def _tick(self):
            self._steps += 1
            if self._steps * _SQLITE_STEP_GRAIN > MAX_SQLITE_STEPS:
                self._exceeded = True
                return 1
            return 0

    _sqlite_budget_classes.classes = (BudgetConnection, BudgetCursor)
    return _sqlite_budget_classes.classes


def _plain_schema_object(kind, rootpage):
    """Why a schema row is not a plain table or index, or None. sqlite gives a
    view, a trigger and a virtual table no root page; a stored table or index
    always has one, so no parsing of the file's SQL text is involved."""
    if kind == "table" and not rootpage:
        return "virtual table"
    if kind not in ("table", "index") or not rootpage:
        return str(kind)
    return None


def _arm_sqlite(connection, context):
    """Bound and screen a fresh connection: the step budget, no ATTACH, no
    code from the file's schema (trusted_schema off), cell sizes checked, and
    only plain tables and indexes in the schema (CWE-1286). A writer needs
    this as much as a reader: a trigger in a planted store runs on its
    INSERT, a view with an INSTEAD OF trigger in place of its table too."""
    connection._context = context
    connection.set_progress_handler(connection._tick, _SQLITE_STEP_GRAIN)
    connection.set_authorizer(_deny_attach)
    connection.execute("PRAGMA trusted_schema=OFF")
    connection.execute("PRAGMA cell_size_check=ON")
    rows = connection.execute(
        "SELECT type, name, rootpage FROM sqlite_master"
    ).fetchall()
    for kind, name, rootpage in rows:
        reason = _plain_schema_object(kind, rootpage)
        if reason is not None:
            connection.close()
            raise PermissionError(
                f"Security Violation [{context}]: the database schema holds a "
                f"{reason} ({sanitize_terminal(str(name))}); only plain tables "
                "and indexes are read"
            )
    return connection


def _deny_attach(action, *_args):
    """The authorizer every read-only connection starts with: no ATTACH or
    DETACH, so no statement run on it can open another file by name."""
    import sqlite3

    if action in (sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH):
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def connect_sqlite_read_only(
    path,
    names=None,
    context="pathsec.connect_sqlite_read_only",
    *,
    required_root=None,
):
    """A read-only sqlite connection bound to the inode of *path*.

    *path* is validated first, inside *required_root* when one is given.
    The connection refuses ATTACH and DETACH (a caller with stricter rules
    replaces that authorizer with its own, which must deny them too), runs no
    SQL from the file's own schema and refuses a schema holding anything but
    plain tables and indexes, and interrupts a statement past
    :data:`MAX_SQLITE_STEPS` virtual-machine steps with a ``PermissionError``.
    *names* lists the database and every sidecar name sqlite may reopen by
    path (:func:`sqlite_names` when omitted). They are pinned first; where the
    platform exposes descriptors as names the database is opened on the pinned
    descriptor itself (``/dev/fd/N``, immutable, read only) so a later change
    to the NAME cannot redirect it (CWE-367); elsewhere it is opened by name
    as a read-only, immutable file URI and the names are verified afterwards.
    Immutable on both routes: a ``-journal`` or ``-wal`` planted beside the
    file is never replayed into the view. The pins are released on return.
    """
    import sqlite3

    text = _checked_path_text(path, context)
    validate_path(text, context=context, required_root=required_root)
    names = sqlite_names(text) if names is None else list(names)
    pins = pin_files(names, context=context)
    factory = _sqlite_budget_classes()[0]
    handle = pins.get(text)
    if handle is not None and os.name == "posix" and os.path.isdir("/dev/fd"):
        uri = "file:/dev/fd/%d?immutable=1&mode=ro" % handle.fileno()
        try:
            connection = sqlite3.connect(uri, uri=True, factory=factory)
            # force the open while the descriptor is still held
            connection.execute("PRAGMA schema_version").fetchall()
        except sqlite3.Error:
            connection = None
        if connection is not None:
            release(pins)
            return _arm_sqlite(connection, context)
    # by name, still read only and immutable (no journal or WAL beside the
    # file is ever replayed, as on the descriptor route); as_uri percent-encodes
    # the path, so a '?' or '#' in it cannot add a parameter
    uri = Path(os.path.abspath(text)).as_uri() + "?immutable=1&mode=ro"
    try:
        connection = sqlite3.connect(uri, uri=True, factory=factory)
    except BaseException:
        release(pins)
        raise
    try:
        verify_pinned(pins, names, context=context)
    except BaseException:
        connection.close()
        raise
    return _arm_sqlite(connection, context)


def connect_sqlite_writable(
    path,
    names=None,
    context="pathsec.connect_sqlite_writable",
    *,
    required_root=None,
):
    """A read-write sqlite connection to the store at *path*, created when
    absent, armed like :func:`connect_sqlite_read_only`.

    *path* is validated first, inside *required_root* when one is given; the
    caller has already judged the directory (``validate_private_dir``), as
    sqlite reopens the store and its sidecars by name. *names* lists the
    database and every sidecar name sqlite may create or reopen beside it
    (:func:`sqlite_names` when omitted). The names that exist are pinned, the
    store is opened by name, and the pins are verified afterwards: each name
    is still the pinned inode or a fresh regular file sqlite created (CWE-367).
    The connection then refuses ATTACH and DETACH, runs no SQL from the file's
    own schema, refuses a schema holding anything but plain tables and
    indexes, and interrupts a statement past :data:`MAX_SQLITE_STEPS` with a
    ``PermissionError``; a trigger or view planted in a store cannot run on
    the caller's writes. The pins are released on return.
    """
    import sqlite3

    text = _checked_path_text(path, context)
    validate_path(text, context=context, required_root=required_root)
    names = sqlite_names(text) if names is None else list(names)
    pins = pin_files(names, context=context)
    factory = _sqlite_budget_classes()[0]
    try:
        connection = sqlite3.connect(text, factory=factory)
    except BaseException:
        release(pins)
        raise
    try:
        verify_pinned(pins, names, context=context)
    except BaseException:
        connection.close()
        raise
    return _arm_sqlite(connection, context)


__all__ = [
    "validate_path",
    "validate_model_resource",
    "validate_tool_path",
    "validate_tool_dir",
    "validate_tool_data_dir",
    "open_package_resource",
    "validate_network_url",
    "validate_zip_archive",
    "open",
    "urlopen",
    "ZipFile",
    "ENFORCE",
    "is_readonly_mount",
    "is_trusted_data_dir",
    "is_trusted_data_file",
    "is_trusted_data_fd",
    "validate_private_dir",
    "validate_name_fragment",
    "make_private_dir",
    "ensure_private_dir",
    "unlink",
    "replace",
    "remove_tree",
    "pin_files",
    "release",
    "verify_pinned",
    "connect_sqlite_read_only",
    "connect_sqlite_writable",
    "sqlite_names",
    "MAX_SQLITE_STEPS",
    "SQLITE_SIDECARS",
]
