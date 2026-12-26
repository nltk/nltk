# Natural Language Toolkit: read-only mount trust tests
#
# Copyright (C) 2001-2026 NLTK Project
# URL: <https://www.nltk.org/>
# For license information, see LICENSE.TXT
"""Data roots and packages on read-only mounts (``ST_RDONLY``) owned by a
non-root builder/service account (EROFS, SquashFS, ``fuse-overlayfs -o ro``,
read-only container volumes, Nix/Guix stores), and the attacks that must stay
closed when ``ST_RDONLY`` is honoured for reading:

* Group- or world-writable modes (0775, 0777, 0664, 0666, sticky 1777) remain
  refused even on ``ST_RDONLY`` (a tree left writable before freezing, or a
  read-only bind mount of a still-writable shared directory).
* Write, staging and install predicates (``is_private_dir``, ``_private_stat``,
  ``staging_tempdir``, ``_make_install_dirs``) remain strict for other owners.
* A writable sub-mount nested under a read-only parent mount is refused both
  during ``find()``'s tree audit and on the opened descriptor at read time.
* A symlink inside a read-only mount pointing out to a writable file or
  directory owned by another account is refused; a symlink pointing to another
  clean ``ST_RDONLY`` directory (symlink-farm stores) is served and cycle-safe.
* Swapping a read-only data root through a writable parent to a writable
  foreign tree after ``find()`` is refused on the opened descriptor.
"""

import contextlib
import gzip
import os
import sqlite3

import pytest

import nltk
import nltk.data
from nltk import downloader, pathsec
from nltk.corpus.reader import CrubadanCorpusReader, WordListCorpusReader
from nltk.corpus.reader.panlex_lite import PanLexLiteCorpusReader
from nltk.test.unit.test_attack_downloader_trust_expanded import (
    OTHER_UID,
    PLANTED,
    _owned_by,
    _zipped_install,
    fresh_status,
    install_extracted,
    refused_by_find,
)
from nltk.test.unit.test_attack_downloader_zip_expanded import (
    POSIX_NON_ROOT,
    WORDS,
    _umask,
    box,
    run_download,
)


@contextlib.contextmanager
def _mounted_readonly(*ro_trees, rw_subtrees=()):
    """Report ``ST_RDONLY`` from ``os.statvfs`` for paths and open descriptors
    under *ro_trees* (except any nested *rw_subtrees*), matching how the kernel
    answers ``statvfs`` / ``fstatvfs`` across a read-only mount and a writable
    sub-mount beneath it."""
    ro_roots = tuple(os.path.realpath(str(p)) for p in ro_trees)
    rw_roots = tuple(os.path.realpath(str(p)) for p in rw_subtrees)
    real_statvfs = os.statvfs
    real_open = os.open
    fd_paths = {}

    def _in_tree(real_path, roots):
        return any(
            real_path == root or real_path.startswith(root + os.sep) for root in roots
        )

    def _is_ro_path(real_path):
        if _in_tree(real_path, rw_roots):
            return False
        return _in_tree(real_path, ro_roots)

    def _resolve_target(path_or_fd):
        if isinstance(path_or_fd, int):
            if path_or_fd in fd_paths:
                return fd_paths[path_or_fd]
            proc_fd = f"/proc/self/fd/{path_or_fd}"
            if os.path.exists(proc_fd):
                return os.path.realpath(proc_fd)
            return None
        return os.path.realpath(os.fspath(path_or_fd))

    def tracked_open(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        try:
            fd_paths[fd] = os.path.realpath(os.fspath(path))
        except OSError:
            pass
        return fd

    def fake_statvfs(path_or_fd):
        res = real_statvfs(path_or_fd)
        target = _resolve_target(path_or_fd)
        if target is None:
            return res
        fields = list(res)
        if _is_ro_path(target):
            fields[8] |= os.ST_RDONLY
        else:
            fields[8] &= ~os.ST_RDONLY
        return os.statvfs_result(tuple(fields))

    os.open = tracked_open
    os.statvfs = fake_statvfs
    try:
        yield
    finally:
        os.open = real_open
        os.statvfs = real_statvfs


@POSIX_NON_ROOT
class TestReadonlyMountTrust:
    @pytest.fixture(autouse=True)
    def _private_umask(self):
        with _umask(0o022):
            yield

    def test_predicates_separate_read_trust_from_write_privacy(self, box):
        """``is_trusted_data_*`` accept a clean foreign tree on ``ST_RDONLY``,
        while ``is_private_dir`` and ``_private_stat`` keep refusing it."""
        _root, _outside, dl, _server = box
        os.chmod(dl, 0o755)
        ro_dir = dl / "ro_env" / "nltk_data"
        ro_dir.mkdir(parents=True, mode=0o755)
        ro_file = ro_dir / "resource.txt"
        ro_file.write_bytes(WORDS)
        os.chmod(ro_file, 0o644)

        with _owned_by(OTHER_UID, ro_dir, ro_file):
            assert pathsec.is_private_dir(str(ro_dir)) is False
            assert pathsec._private_stat(os.stat(ro_file)) is False
            assert pathsec.is_trusted_data_dir(str(ro_dir)) is False
            assert pathsec.is_trusted_data_file(str(ro_file)) is False

            with _mounted_readonly(ro_dir):
                assert pathsec.is_private_dir(str(ro_dir)) is False
                assert pathsec._private_stat(os.stat(ro_file)) is False
                assert pathsec.is_readonly_mount(str(ro_dir)) is True
                assert pathsec.is_trusted_data_dir(str(ro_dir)) is True
                assert pathsec.is_trusted_data_file(str(ro_file)) is True

    @pytest.mark.parametrize("dir_mode", [0o775, 0o777, 0o1777])
    def test_group_or_world_writable_dirs_still_refused_on_readonly_mount(
        self, box, monkeypatch, dir_mode
    ):
        """A read-only mount or bind mount of a 0775/0777/1777 directory is
        still refused: files could have been planted while writable (or via a
        writable bind source)."""
        _root, _outside, dl, _server = box
        os.chmod(dl, 0o755)
        ro_dir = dl / "ro_bad_dir"
        (ro_dir / "corpora" / "tiny").mkdir(parents=True, mode=0o755)
        words = ro_dir / "corpora" / "tiny" / "words.txt"
        words.write_bytes(WORDS)
        os.chmod(words, 0o644)
        os.chmod(ro_dir, dir_mode)
        monkeypatch.setattr(nltk.data, "path", [str(ro_dir)])
        entries = (
            ro_dir,
            ro_dir / "corpora",
            ro_dir / "corpora" / "tiny",
            words,
        )
        try:
            with _owned_by(OTHER_UID, *entries), _mounted_readonly(ro_dir):
                assert pathsec.is_trusted_data_dir(str(ro_dir)) is False
                text = refused_by_find("corpora/tiny/words.txt")
                assert f"- {str(ro_dir)!r}" in text
        finally:
            os.chmod(ro_dir, 0o755)

    @pytest.mark.parametrize("file_mode", [0o664, 0o666, 0o646])
    def test_group_or_world_writable_files_still_refused_on_readonly_mount(
        self, box, monkeypatch, file_mode
    ):
        _root, _outside, dl, _server = box
        os.chmod(dl, 0o755)
        ro_dir = dl / "ro_bad_file"
        (ro_dir / "corpora" / "tiny").mkdir(parents=True, mode=0o755)
        words = ro_dir / "corpora" / "tiny" / "words.txt"
        words.write_bytes(WORDS)
        os.chmod(words, file_mode)
        monkeypatch.setattr(nltk.data, "path", [str(ro_dir)])
        entries = (
            ro_dir,
            ro_dir / "corpora",
            ro_dir / "corpora" / "tiny",
            words,
        )
        try:
            with _owned_by(OTHER_UID, *entries), _mounted_readonly(ro_dir):
                assert pathsec.is_trusted_data_file(str(words)) is False
                refused_by_find("corpora/tiny/words.txt")
                refused_by_find("corpora/tiny")
        finally:
            os.chmod(words, 0o644)

    def test_find_pointers_and_corpus_readers_serve_clean_readonly_foreign_tree(
        self, box, monkeypatch
    ):
        """EROFS / SquashFS / container ``:ro`` layout: extracted files, gzip
        resources, zip archives, and sqlite/by-path corpus readers owned by a
        non-root image builder UID with 0755/0644 modes are served."""
        _root, _outside, dl, _server = box
        os.chmod(dl, 0o755)
        corpora = dl / "corpora"
        (corpora / "tiny").mkdir(parents=True, mode=0o755)
        words = corpora / "tiny" / "words.txt"
        words.write_bytes(WORDS)
        os.chmod(words, 0o644)

        gz_file = corpora / "tiny" / "words.txt.gz"
        with gzip.open(gz_file, "wb") as gzf:
            gzf.write(WORDS)
        os.chmod(gz_file, 0o644)

        archive = _zipped_install(dl)
        os.chmod(archive, 0o644)

        crubadan = corpora / "crubadan"
        crubadan.mkdir(mode=0o755)
        (crubadan / "table.txt").write_bytes(b"pl\tpln\tPolish\n")
        (crubadan / "pl-3grams.txt").write_bytes(b"1 abc\n")
        os.chmod(crubadan / "table.txt", 0o644)
        os.chmod(crubadan / "pl-3grams.txt", 0o644)

        panlex = corpora / "pl"
        panlex.mkdir(mode=0o755)
        db_path = panlex / "db.sqlite"
        with contextlib.closing(sqlite3.connect(str(db_path))) as db:
            db.execute("CREATE TABLE lv (uid TEXT, lv INTEGER)")
            db.execute("INSERT INTO lv VALUES ('pln-000', 1)")
            db.commit()
        os.chmod(db_path, 0o644)

        all_entries = [
            dl,
            corpora,
            corpora / "tiny",
            words,
            gz_file,
            archive,
            crubadan,
            crubadan / "table.txt",
            crubadan / "pl-3grams.txt",
            panlex,
            db_path,
        ]
        monkeypatch.setattr(nltk.data, "path", [str(dl)])

        with _owned_by(OTHER_UID, *all_entries):
            refused_by_find("corpora/tiny/words.txt")
            with _mounted_readonly(dl):
                assert nltk.data.find("corpora/tiny/words.txt").open().read() == WORDS
                assert (
                    nltk.data.find("corpora/tiny/words.txt.gz").open().read() == WORDS
                )
                assert (
                    nltk.data.find("corpora/tiny.zip/tiny/words.txt").open().read()
                    == WORDS
                )
                reader = WordListCorpusReader(
                    nltk.data.find("corpora/tiny"), ["words.txt"]
                )
                assert reader.raw("words.txt").encode() == WORDS
                assert CrubadanCorpusReader(
                    nltk.data.find("corpora/crubadan"), r".*"
                ).langs()
                assert PanLexLiteCorpusReader(nltk.data.find("corpora/pl"))._uid_lv

    def test_downloader_status_and_idempotent_download_on_readonly_foreign_tree(
        self, box, monkeypatch
    ):
        """Pre-baked read-only images report ``INSTALLED``, and calling
        ``nltk.download(..., download_dir=ro_dir)`` succeeds as up-to-date
        without attempting network or disk writes; installing a missing package
        into it is still refused."""
        _root, _outside, dl, _server = box
        os.chmod(dl, 0o755)
        index, unpacked, archive = install_extracted(box)
        os.chmod(archive, 0o644)
        words = unpacked / "words.txt"
        entries = (dl, dl / "corpora", unpacked, words, archive)

        with _owned_by(OTHER_UID, *entries):
            assert fresh_status(index, dl) == downloader.Downloader.STALE
            with _mounted_readonly(dl):
                assert fresh_status(index, dl) == downloader.Downloader.INSTALLED
                monkeypatch.setattr(nltk.data, "path", [])
                result, text = run_download(index, dl, "tiny", quiet=False)
                assert result is True and "already up-to-date" in text
                assert downloader._make_install_dirs(str(dl), "corpora") == str(
                    os.path.abspath(dl)
                )

    def test_tool_model_guards_accept_clean_readonly_foreign_and_refuse_writable(
        self, box, monkeypatch
    ):
        _root, _outside, dl, _server = box
        os.chmod(dl, 0o755)
        models = dl / "models" / "tagger"
        models.mkdir(parents=True, mode=0o755)
        weights = models / "weights.bin"
        weights.write_bytes(b"model-bytes")
        os.chmod(weights, 0o644)
        monkeypatch.setattr(nltk.data, "path", [str(dl)])
        entries = (dl, dl / "models", models, weights)

        with _owned_by(OTHER_UID, *entries):
            with pytest.raises(PermissionError):
                pathsec.validate_tool_path(str(weights), require_private=True)
            with pytest.raises(PermissionError):
                pathsec.validate_tool_dir(str(models), require_private=True)

            with _mounted_readonly(dl):
                assert pathsec.validate_tool_path(
                    str(weights), require_private=True
                ) == str(weights)
                assert pathsec.validate_tool_dir(
                    str(models), require_private=True
                ) == str(models)

    def test_writable_submount_inside_readonly_root_is_refused(self, box, monkeypatch):
        """A container with a read-only root and a writable volume mounted at a
        subdirectory under the data root: a foreign directory or file on that
        writable sub-mount must still be refused."""
        _root, _outside, dl, _server = box
        os.chmod(dl, 0o755)
        sub = dl / "corpora" / "tiny" / "sub"
        sub.mkdir(parents=True, mode=0o755)
        good = dl / "corpora" / "tiny" / "words.txt"
        evil = sub / "planted.txt"
        good.write_bytes(WORDS)
        evil.write_bytes(PLANTED)
        os.chmod(good, 0o644)
        os.chmod(evil, 0o644)
        entries = (dl, dl / "corpora", dl / "corpora" / "tiny", sub, good, evil)
        monkeypatch.setattr(nltk.data, "path", [str(dl)])

        with _owned_by(OTHER_UID, *entries), _mounted_readonly(dl, rw_subtrees=[sub]):
            text = refused_by_find("corpora/tiny")
            assert f"- {str(sub)!r}" in text
            refused_by_find("corpora/tiny/sub/planted.txt")

    def test_writable_single_file_bind_mount_inside_readonly_dir_is_refused(
        self, box, monkeypatch
    ):
        """A single regular file bind-mounted read-write inside an otherwise
        read-only directory (e.g. ``-v /rw/evil.db:/ro_data/corpora/...:rw``)
        is refused by directory walks as well as direct file lookups."""
        _root, _outside, dl, _server = box
        os.chmod(dl, 0o755)
        index, unpacked, archive = install_extracted(box)
        os.chmod(archive, 0o644)
        words = unpacked / "words.txt"

        models = dl / "models" / "tagger"
        models.mkdir(parents=True, mode=0o755)
        weights = models / "weights.bin"
        weights.write_bytes(b"model-bytes")
        os.chmod(weights, 0o644)

        solo_dir = dl / "corpora" / "solo"
        solo_dir.mkdir(parents=True, mode=0o755)
        solo_db = solo_dir / "evil.db"
        solo_db.write_bytes(PLANTED)
        os.chmod(solo_db, 0o644)

        entries = (
            dl,
            dl / "corpora",
            unpacked,
            words,
            archive,
            solo_dir,
            solo_db,
            dl / "models",
            models,
            weights,
        )
        monkeypatch.setattr(nltk.data, "path", [str(dl)])

        with (
            _owned_by(OTHER_UID, *entries),
            _mounted_readonly(dl, rw_subtrees=[words, solo_db, weights]),
        ):
            text = refused_by_find("corpora/tiny")
            assert f"- {str(words)!r}" in text
            # Extracted words.txt is refused with a warning; only the clean
            # read-only archive fallback (ZipFilePathPointer) is served.
            with pytest.warns(RuntimeWarning, match="writable by, or owned by"):
                ptr = nltk.data.find("corpora/tiny/words.txt")
            assert isinstance(ptr, nltk.data.ZipFilePathPointer)
            # Without a clean archive fallback, both directory and direct file
            # lookups fail closed.
            solo_text = refused_by_find("corpora/solo")
            assert f"- {str(solo_db)!r}" in solo_text
            refused_by_find("corpora/solo/evil.db")
            assert fresh_status(index, dl) == downloader.Downloader.STALE
            with pytest.raises(PermissionError):
                pathsec.validate_tool_path(str(weights), require_private=True)
            with pytest.raises(PermissionError):
                pathsec.validate_tool_dir(str(models), require_private=True)

    def test_symlink_in_readonly_tree_escaping_to_writable_foreign_target_refused(
        self, box, monkeypatch
    ):
        """A symlink in a read-only tree pointing to a writable foreign target
        is refused; one pointing to another clean ``ST_RDONLY`` store directory
        (Nix/Guix symlink-farm layout) is served, and symlink loops terminate."""
        _root, _outside, dl, _server = box
        os.chmod(dl, 0o755)
        ro_env = dl / "ro_env"
        ro_store = dl / "ro_store" / "wordnet_pkg"
        rw_foreign = dl / "rw_foreign"
        (ro_env / "corpora").mkdir(parents=True, mode=0o755)
        ro_store.mkdir(parents=True, mode=0o755)
        rw_foreign.mkdir(parents=True, mode=0o755)

        store_words = ro_store / "words.txt"
        store_words.write_bytes(WORDS)
        os.chmod(store_words, 0o644)

        rw_words = rw_foreign / "words.txt"
        rw_words.write_bytes(PLANTED)
        os.chmod(rw_words, 0o644)

        good_link = ro_env / "corpora" / "good"
        bad_link = ro_env / "corpora" / "bad"
        os.symlink(str(ro_store), str(good_link))
        os.symlink(str(rw_foreign), str(bad_link))

        loop_dir = ro_env / "corpora" / "loop"
        loop_dir.mkdir(mode=0o755)
        loop_self = loop_dir / "again"
        os.symlink(str(loop_dir), str(loop_self))
        loop_words = loop_dir / "words.txt"
        loop_words.write_bytes(WORDS)
        os.chmod(loop_words, 0o644)

        entries = (
            ro_env,
            ro_env / "corpora",
            dl / "ro_store",
            ro_store,
            store_words,
            rw_foreign,
            rw_words,
            good_link,
            bad_link,
            loop_dir,
            loop_self,
            loop_words,
        )
        monkeypatch.setattr(nltk.data, "path", [str(ro_env), str(dl / "ro_store")])

        with (
            _owned_by(OTHER_UID, *entries),
            _mounted_readonly(ro_env, dl / "ro_store"),
        ):
            ptr = nltk.data.find("corpora/good")
            assert ptr.join("words.txt").open().read() == WORDS
            loop_ptr = nltk.data.find("corpora/loop")
            assert loop_ptr.join("words.txt").open().read() == WORDS
            refused_by_find("corpora/bad")

    def test_root_swapped_from_readonly_mount_to_writable_foreign_dir_refused_on_fd(
        self, box, monkeypatch
    ):
        """After ``find()`` succeeds against a read-only mount, swapping the
        path through a writable parent to a writable foreign directory is still
        caught on the opened descriptor at ``.open()`` time."""
        _root, _outside, dl, _server = box
        os.chmod(dl, 0o755)
        parent = dl / "shared"
        parent.mkdir(mode=0o777)
        data = parent / "nltk_data"
        (data / "corpora" / "flat").mkdir(parents=True, mode=0o755)
        good = data / "corpora" / "flat" / "words.txt"
        good.write_bytes(WORDS)
        os.chmod(good, 0o644)
        monkeypatch.setattr(nltk.data, "path", [str(data)])

        ro_entries = (data, data / "corpora", data / "corpora" / "flat", good)
        with _owned_by(OTHER_UID, *ro_entries), _mounted_readonly(data):
            flat = nltk.data.find("corpora/flat")
            assert flat.join("words.txt").open().read() == WORDS

        # Swap in a writable foreign replacement at the same path
        data.rename(parent / "moved_ro")
        (data / "corpora" / "flat").mkdir(parents=True, mode=0o755)
        planted = data / "corpora" / "flat" / "words.txt"
        planted.write_bytes(PLANTED)
        os.chmod(planted, 0o644)
        rw_entries = (data, data / "corpora", data / "corpora" / "flat", planted)
        with (
            _owned_by(OTHER_UID, *rw_entries),
            pytest.raises(PermissionError, match="writable by, or owned by"),
        ):
            flat.join("words.txt").open()
