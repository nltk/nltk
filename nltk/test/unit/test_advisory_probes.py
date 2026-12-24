"""Offline gate over the per-advisory security probes.

Runs every probe and fails on any VULNERABLE. The negative controls break one
guard in-process and assert the probe flips to VULNERABLE, so a probe cannot
pass by never reaching the sink.
"""

import gc
import importlib
import json
import os
import pathlib
import pkgutil
import re
import shutil
import tempfile
import types
import warnings
from collections import Counter
from collections.abc import Callable

import pytest

from nltk.test.unit import security_probes as probes
from nltk.test.unit import test_advisory_coverage_ci as covci
from nltk.test.unit.conftest import make_home_dir
from nltk.test.unit.security_probes import _base


def test_each_ghsa_module_registers_exactly_one_probe():
    """Every ghsa_*.py module registers exactly one probe, and vice versa.

    No hard-coded count: discover the modules the way __init__ does and require
    a 1:1 mapping. Catches a module that failed to register (partial import), a
    forgotten @probe, a typo'd id, or a double registration -- and self-updates
    as advisories are added.
    """
    ghsa_modules = {
        f"{probes.__name__}.{module.name}"
        for module in pkgutil.iter_modules(probes.__path__)
        if module.name.startswith("ghsa_")
    }
    assert ghsa_modules, "no ghsa_* probe modules discovered -- package broken?"

    registered = Counter(fn.__module__ for fn in probes.PROBES.values())
    missing = ghsa_modules - set(registered)
    extra = set(registered) - ghsa_modules
    duplicated = {mod: n for mod, n in registered.items() if n > 1}

    assert not missing, f"ghsa_* modules with no registered probe: {sorted(missing)}"
    assert not extra, f"probes registered outside a ghsa_* module: {sorted(extra)}"
    assert not duplicated, f"modules registering more than one probe: {duplicated}"
    assert len(probes.PROBES) == len(ghsa_modules)


def test_no_advisory_is_vulnerable():
    problems = []
    for ghsa in sorted(probes.PROBES):
        try:
            status, evidence = probes.PROBES[ghsa]()
        except Exception as exc:  # a crashing probe is not a pass
            problems.append(f"{ghsa} ERROR {type(exc).__name__}: {exc}")
        else:
            if status == probes.VULNERABLE:
                problems.append(f"{ghsa} VULNERABLE: {evidence}")
    assert not problems, "\n  ".join([""] + problems)


def test_probe_ids_are_wellformed():
    bad = [g for g in probes.PROBES if not re.fullmatch(r"GHSA(-[a-z0-9]{4}){3}", g)]
    assert not bad, bad


# --- negative controls: prove the probes have teeth ---------------------------


def test_pathsec_enforce_probe_has_teeth():
    import nltk.pathsec as pathsec

    probe = probes.PROBES["GHSA-p3m8-78j2-g5p3"]
    original = pathsec.ENFORCE
    try:
        pathsec.ENFORCE = False
        assert probe()[0] == probes.VULNERABLE
    finally:
        pathsec.ENFORCE = original
    assert probe()[0] == probes.FIXED


def test_model_artifact_probe_has_teeth():
    """Turn containment off and the probe must escape the sandbox.

    The payload has to genuinely reach the sink: a traversal that lands on a
    non-existent path errors out and would score FIXED no matter what the guards
    do, which is how this probe used to pass with every guard disabled.
    """
    import nltk.data
    import nltk.pathsec as pathsec

    probe = probes.PROBES["GHSA-8mgp-746c-j5xp"]
    reject, enforce = nltk.data._reject_unsafe_no_protocol, pathsec.ENFORCE
    try:
        nltk.data._reject_unsafe_no_protocol = lambda url: None
        pathsec.ENFORCE = False
        assert probe()[0] == probes.VULNERABLE
    finally:
        nltk.data._reject_unsafe_no_protocol, pathsec.ENFORCE = reject, enforce
    assert probe()[0] == probes.FIXED


def test_model_artifact_probe_covers_every_api_the_advisory_names():
    """The probe must drive the APIs the advisory lists, not only the loader.

    The advisory names six model-artifact entry points. A probe that exercises
    ``nltk.data.load`` alone reports FIXED while any one of them regresses, which
    is the failure this list pins shut.
    """
    from nltk.test.unit.security_probes import ghsa_8mgp_746c_j5xp as mod

    labels = {label for label, _ in mod._attempts(str(pathlib.Path.home()))}
    for named in (
        "TransitionParser.train",
        "TransitionParser.parse",
        "AveragedPerceptron.save",
        "AveragedPerceptron.load",
        "PerceptronTagger.save_to_json",
        "save_maxent_params",
    ):
        assert named in labels, f"advisory API {named} is not probed"


def test_maxent_load_bare_open_probe_has_teeth():
    """Restore the advisory's own bug and the probe must flip to VULNERABLE.

    ``load_maxent_params`` read the four tab files through ``builtins.open``
    on a caller path, outside the sandbox (GHSA-59f9-gqg8-mqpj). Putting that
    back is the exact regression the probe exists to catch, so it must not
    stay FIXED through it, for a str, a Path or a pointer argument.
    """
    import numpy

    from nltk.classify import maxent
    from nltk.tabdata import MaxentDecoder

    probe = probes.PROBES["GHSA-59f9-gqg8-mqpj"]
    guarded = maxent.load_maxent_params

    def bare_load(tab_dir):
        mdec, base = MaxentDecoder(), os.fspath(tab_dir)
        with open(os.path.join(base, "weights.txt")) as fin:
            wgt = numpy.array(list(map(numpy.float64, mdec.txt2list(fin))))
        with open(os.path.join(base, "mapping.tab")) as fin:
            mpg = mdec.tupkey2dict(fin)
        with open(os.path.join(base, "labels.txt")) as fin:
            lab = mdec.txt2list(fin)
        with open(os.path.join(base, "alwayson.tab")) as fin:
            aon = mdec.tab2ivdict(fin)
        return wgt, mpg, lab, aon

    maxent.load_maxent_params = bare_load
    try:
        status, evidence = probe()
    finally:
        maxent.load_maxent_params = guarded
    assert status == probes.VULNERABLE, evidence
    for face in ("load(pointer)", "load(str)", "load(Path)"):
        assert face + " read" in evidence, evidence
    assert probe()[0] == probes.FIXED


def test_maxent_save_bare_open_probe_has_teeth():
    """The save half of the same probe: a writer that opens the caller path
    with ``builtins.open`` lands the parameter files outside every root, and
    the probe must report it rather than stay FIXED on the load half alone."""
    from nltk.classify import maxent

    probe = probes.PROBES["GHSA-59f9-gqg8-mqpj"]
    guarded = maxent.save_maxent_params

    def bare_save(wgt, mpg, lab, aon, tab_dir=None):
        os.makedirs(tab_dir, exist_ok=True)
        with open(os.path.join(tab_dir, "weights.txt"), "w") as fout:
            fout.write("\n".join(map(repr, wgt.tolist())))
        return tab_dir

    maxent.save_maxent_params = bare_save
    try:
        status, evidence = probe()
    finally:
        maxent.save_maxent_params = guarded
    assert status == probes.VULNERABLE, evidence
    assert "save wrote ['weights.txt']" in evidence, evidence
    assert probe()[0] == probes.FIXED


def test_perceptron_bare_open_probe_has_teeth():
    """Restore the advisory's own bug and the probe must flip to VULNERABLE.

    ``AveragedPerceptron.save``/``load`` used ``builtins.open`` on a caller path.
    Putting that back is the exact regression this probe exists to catch, so it
    must not stay FIXED through it.
    """
    import json as _json

    from nltk.tag.perceptron import AveragedPerceptron

    probe = probes.PROBES["GHSA-8mgp-746c-j5xp"]
    saved, loaded = AveragedPerceptron.save, AveragedPerceptron.load

    def bare_save(self, path):
        with open(path, "w") as fout:
            return _json.dump(self.weights, fout)

    def bare_load(self, path):
        with open(path) as fin:
            self.weights = _json.load(fin)

    try:
        AveragedPerceptron.save, AveragedPerceptron.load = bare_save, bare_load
        assert probe()[0] == probes.VULNERABLE
    finally:
        AveragedPerceptron.save, AveragedPerceptron.load = saved, loaded
    assert probe()[0] == probes.FIXED


def test_perceptron_save_to_json_validation_has_teeth():
    """Restore the tagger's pre-fix destination handling and it must escape again.

    All THREE of its guards go: the sandbox check on ``loc``, the tool-path
    directory guard the tagger branch added in front of it, and (on the Windows
    branch, where there is no pinned dir_fd to write through) the sandboxed
    per-file open. Neutering fewer leaves another holding, which is the point of
    having them -- and is why this control has to remove the whole set.
    """
    import builtins
    import os

    import nltk.pathsec as pathsec
    import nltk.tag.perceptron as perceptron

    probe = probes.PROBES["GHSA-8mgp-746c-j5xp"]
    validate = perceptron.validate_path
    opener = perceptron.pathsec_open
    tool_dir = perceptron.validate_tool_dir
    tool_path = perceptron.validate_tool_path
    try:
        perceptron.validate_path = lambda *args, **kwargs: None
        perceptron.validate_tool_dir = lambda value, *a, **k: os.fspath(value)
        perceptron.validate_tool_path = lambda value, *a, **k: os.fspath(value)
        perceptron.pathsec_open = lambda path, mode="r", **kwargs: builtins.open(
            path, mode
        )
        assert probe()[0] == probes.VULNERABLE
    finally:
        perceptron.validate_path = validate
        perceptron.pathsec_open = opener
        perceptron.validate_tool_dir = tool_dir
        perceptron.validate_tool_path = tool_path
    assert probe()[0] == probes.FIXED
    assert perceptron.validate_path is pathsec.validate_path
    assert perceptron.pathsec_open is pathsec.open
    assert perceptron.validate_tool_dir is pathsec.validate_tool_dir
    assert perceptron.validate_tool_path is pathsec.validate_tool_path


def test_perceptron_load_does_not_widen_the_sandbox():
    """A caller-supplied model dir must never become an allowed root.

    ``load_from_json`` used to append a private caller directory to
    ``nltk.data.path``, which turns the containment check off for that path (and
    every later read under it) process-wide.
    """
    import nltk.data
    from nltk.tag.perceptron import PerceptronTagger

    before = list(nltk.data.path)
    outside = pathlib.Path(make_home_dir(".nltk_widen_"))
    try:
        (outside / "averaged_perceptron_tagger_xx.weights.json").write_text("{}")
        try:
            PerceptronTagger(load=False).load_from_json(lang="xx", loc=str(outside))
        except Exception:
            pass
        assert list(nltk.data.path) == before, "caller dir was added to nltk.data.path"
    finally:
        nltk.data.path[:] = before
        shutil.rmtree(outside, ignore_errors=True)


def test_pickle_allowlist_probe_has_teeth():
    from nltk.picklesec import AllowlistUnpickler

    probe = probes.PROBES["GHSA-x99w-6fgc-pmfw"]
    original = AllowlistUnpickler.find_class
    try:
        AllowlistUnpickler.find_class = lambda self, module, name: __import__(
            module, fromlist=[name.split(".")[0]]
        )
        assert probe()[0] == probes.VULNERABLE
    finally:
        AllowlistUnpickler.find_class = original
    assert probe()[0] == probes.FIXED


def test_redos_probe_has_teeth():
    # A real (a+)+$ blow-up would run for minutes (the probe times, does not
    # interrupt), so sleep just past a lowered budget instead.
    import time

    import nltk.text as text_module

    module = importlib.import_module(
        "nltk.test.unit.security_probes.ghsa_rrv8_h7p8_rx55"
    )
    probe = probes.PROBES["GHSA-rrv8-h7p8-rx55"]
    original_findall, original_budget = text_module.Text.findall, module.DOS_BUDGET
    try:
        module.DOS_BUDGET = 0.3
        text_module.Text.findall = lambda self, regexp: time.sleep(0.6)
        assert probe()[0] == probes.VULNERABLE
    finally:
        text_module.Text.findall = original_findall
        module.DOS_BUDGET = original_budget
    assert probe()[0] == probes.FIXED


def test_escape_probe_has_teeth():
    # Guards the corpus-reader family. A reader that returns the outside-root
    # file must be caught as VULNERABLE; a security rejection is FIXED; an
    # incidental failure that never reached a guard is STATIC, not a pass.
    from nltk.test.unit.security_probes import _base

    if not _base.OUTSIDE_TARGET:
        import pytest

        pytest.skip("no outside-root target on this platform")

    leaky = lambda box: open(box.target, encoding="utf-8").read()
    assert _base.escape_probe([("leaky", leaky)])[0] == probes.VULNERABLE

    def blocked(box):
        raise PermissionError("Security Violation: outside root")

    assert _base.escape_probe([("blocked", blocked)])[0] == probes.FIXED

    def incidental(box):
        raise FileNotFoundError("no such file")

    assert _base.escape_probe([("incidental", incidental)])[0] == probes.STATIC


def test_traversal_probe_has_teeth(monkeypatch):
    import nltk.data

    # Inject a target so the control runs where /etc/passwd is absent (Windows);
    # the module imports OUTSIDE_TARGET/CANARY by value, so patch them there.
    module = importlib.import_module(
        "nltk.test.unit.security_probes.ghsa_m42h_3232_vpv3"
    )
    monkeypatch.setattr(module, "OUTSIDE_TARGET", "/etc/passwd", raising=False)
    monkeypatch.setattr(module, "OUTSIDE_CANARY", "root:", raising=False)
    monkeypatch.setattr(nltk.data, "load", lambda *a, **k: "root:x:0:0:/root")
    assert probes.PROBES["GHSA-m42h-3232-vpv3"]()[0] == probes.VULNERABLE


def test_proxy_ssrf_probe_has_teeth():
    """Neuter the proxied-fetch refusal; the probe must report VULNERABLE.

    Guards against a false FIXED where the fetch merely fails downstream (the
    fake proxy is unreachable) instead of being refused by the guard.
    """
    import nltk.pathsec as pathsec

    probe = probes.PROBES["GHSA-6ww7-3frv-cqxh"]
    original = pathsec._reject_unpinnable_proxied_fetch
    try:
        pathsec._reject_unpinnable_proxied_fetch = lambda url: None
        assert probe()[0] == probes.VULNERABLE
    finally:
        pathsec._reject_unpinnable_proxied_fetch = original
    assert probe()[0] == probes.FIXED


def test_escape_probes_reach_the_sink():
    """With enforcement off, the file-read probes must actually leak the file.

    This is the proof the corpus-reader attacks reach the guarded read rather
    than fizzling before it: flip pathsec.ENFORCE off and the ENFORCE-gated
    probes read /etc/passwd -> VULNERABLE; on, they block -> FIXED.
    """
    import nltk.pathsec as pathsec
    from nltk.test.unit.security_probes import _base

    if not _base.OUTSIDE_TARGET:
        import pytest

        pytest.skip("no outside-root target on this platform")

    original = pathsec.ENFORCE
    for ghsa in ("GHSA-x5ph-mj9p-rfr8", "GHSA-72r2-7mfr-5xr9"):
        probe = probes.PROBES[ghsa]
        try:
            pathsec.ENFORCE = False
            assert probe()[0] == probes.VULNERABLE, "%s never reached the read" % ghsa
        finally:
            pathsec.ENFORCE = original
        assert probe()[0] == probes.FIXED


def test_xss_probe_has_teeth():
    """Neuter html.escape in the wordnet app; the reflected <script> must be
    caught as VULNERABLE, proving the probe reaches the response sink."""
    from nltk.data import find

    try:
        find("corpora/wordnet.zip")
    except LookupError:
        import pytest

        pytest.skip("wordnet corpus unavailable")

    import nltk.app.wordnet_app as wa

    probe = probes.PROBES["GHSA-gfwx-w7gr-fvh7"]
    real = wa.html.escape
    try:
        wa.html.escape = lambda s, quote=True: s  # identity: no escaping
        assert probe()[0] == probes.VULNERABLE
    finally:
        wa.html.escape = real
    assert probe()[0] == probes.FIXED


def test_hardlink_write_probe_has_teeth():
    """Replace the hardened opener with a bare open; the symlink/hardlink write
    escape must be caught as VULNERABLE."""
    import builtins

    import nltk.pathsec as pathsec

    if os.name != "posix":
        import pytest

        pytest.skip("hardened write path is POSIX-only")

    probe = probes.PROBES["GHSA-f794-5jv7-7672"]
    real = pathsec._hardened_open
    try:
        pathsec._hardened_open = lambda raw, mode, context, required_root, **kw: (
            builtins.open(raw, mode, **kw)
        )
        assert probe()[0] == probes.VULNERABLE
    finally:
        pathsec._hardened_open = real
    assert probe()[0] == probes.FIXED


def test_shutdown_token_probe_has_teeth():
    """Bypass the per-process shutdown-token check; a token-less shutdown request
    must be caught as VULNERABLE (it would reach os._exit)."""
    import nltk.app.wordnet_app as wa

    probe = probes.PROBES["GHSA-jm6w-m3j8-898g"]
    real = wa.MyServerHandler._shutdown_authorized
    try:
        wa.MyServerHandler._shutdown_authorized = lambda self: True
        assert probe()[0] == probes.VULNERABLE
    finally:
        wa.MyServerHandler._shutdown_authorized = real
    assert probe()[0] == probes.FIXED


def test_graphviz_search_probe_has_teeth():
    """Make find_binary hand back the bare CWD name; the probe must flag the
    planted ./dot as VULNERABLE."""
    import nltk.internals as internals

    probe = probes.PROBES["GHSA-6hwm-xvph-95vm"]
    real = internals.find_binary
    try:
        internals.find_binary = lambda name, *a, **k: name  # returns the CWD hit
        assert probe()[0] == probes.VULNERABLE
    finally:
        internals.find_binary = real
    assert probe()[0] == probes.FIXED


class TestProbeDiscoveryIsolation:
    """The probe package discovers and imports only from its own directory.

    __init__ populates PROBES by iterating ``pkgutil.iter_modules(__path__)`` and
    importing each ``ghsa_*`` module by fully-qualified name. These attacks prove
    that discovery cannot be redirected to attacker-controlled code planted on
    ``sys.path`` or in the CWD -- the trust boundary is write access to the
    installed package directory itself, which is already full compromise.
    """

    @staticmethod
    def _plant(dirpath, name, marker):
        """Write a ghsa_*.py that drops ``marker`` when imported (proves exec)."""
        os.makedirs(dirpath, exist_ok=True)
        (pathlib.Path(dirpath) / f"{name}.py").write_text(
            f"import pathlib; pathlib.Path({str(marker)!r}).write_text('x')\n"
        )

    def test_attacker_module_on_syspath_is_not_imported(self, tmp_path, monkeypatch):
        marker = tmp_path / "pwned"
        attacker = tmp_path / "attacker_dir"
        self._plant(str(attacker), "ghsa_attacker_aaaa_bbbb", marker)
        monkeypatch.syspath_prepend(str(attacker))

        importlib.reload(probes)

        assert not marker.exists(), "a ghsa_* module on sys.path was executed"
        assert "GHSA-attacker-aaaa-bbbb" not in probes.PROBES

    def test_cwd_planted_module_is_not_imported(self, tmp_path, monkeypatch):
        marker = tmp_path / "pwned"
        self._plant(str(tmp_path), "ghsa_cwd_cccc_dddd", marker)
        self._plant(str(tmp_path), "advisories", marker)  # the old bare-name vector
        monkeypatch.chdir(tmp_path)

        importlib.reload(probes)

        assert not marker.exists(), "a ghsa_*/advisories module in the CWD was executed"

    def test_discovery_scans_only_the_package_directory(self):
        discovered = {m.name for m in pkgutil.iter_modules(probes.__path__)}
        on_disk = {p.stem for p in pathlib.Path(probes.__path__[0]).glob("*.py")}
        assert (
            discovered <= on_disk
        ), "discovery listed a module outside the package dir"

    def test_all_imports_are_qualified_under_the_package(self, monkeypatch):
        issued = []
        real_import = importlib.import_module

        def spy(name, *args, **kwargs):
            issued.append(name)
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(importlib, "import_module", spy)
        importlib.reload(probes)

        prefix = probes.__name__ + "."
        unqualified = [n for n in issued if not n.startswith(prefix)]
        assert (
            not unqualified
        ), f"imports not under the package namespace: {unqualified}"


class TestReadSource:
    """``_base.read_source`` reads a module's source without leaking the FD.

    It used a bare ``open(module.__file__).read()`` that left the descriptor for
    the garbage collector. ``Path.read_text`` closes it eagerly. (The reader only
    ever takes hardcoded ``nltk.*`` literals from the probes -- no untrusted
    input reaches it -- so the only defect to fix is the leak.)
    """

    def test_reads_real_nltk_source(self):
        assert "class Downloader" in _base.read_source("nltk.downloader")

    def test_no_descriptor_leak_under_repeated_reads(self):
        # A bare open().read() leaves the file object for the GC to close, which
        # emits a ResourceWarning. Promote it to an error and force collection:
        # Path.read_text closes eagerly, so the loop stays silent.
        with warnings.catch_warnings():
            warnings.simplefilter("error", ResourceWarning)
            for _ in range(200):
                _base.read_source("nltk.downloader")
            gc.collect()


class _FakeResp:
    """Minimal stand-in for a urllib response: a body plus a Link header."""

    def __init__(self, payload, link=None):
        self._body = json.dumps(payload).encode()
        self.headers = {"Link": link} if link else {}

    def read(self, size=-1):
        return self._body if size < 0 else self._body[:size]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _serve(pages, monkeypatch):
    """Route urlopen to ``pages`` (url -> _FakeResp), offline."""

    def fake_urlopen(request, timeout=None):
        url = request.full_url
        if url not in pages:
            raise AssertionError(f"unexpected url requested: {url}")
        return pages[url]

    monkeypatch.setattr(covci.urllib.request, "urlopen", fake_urlopen)


class TestAdvisoryPagination:
    """The coverage fetch must not silently stop at GitHub's 100-per-page cap.

    A single un-paginated request drops advisories past 100, so a real coverage
    gap in that tail would pass unnoticed. These offline tests drive the Link
    header logic with a fake urlopen -- no network.
    """

    def test_next_url_parses_on_origin_rel_next(self):
        nxt = covci._API_ORIGIN + "?per_page=100&page=2"
        last = covci._API_ORIGIN + "?per_page=100&page=9"
        header = f'<{nxt}>; rel="next", <{last}>; rel="last"'
        assert covci._next_url(header) == nxt

    def test_next_url_absent_or_off_origin_is_none(self):
        last = covci._API_ORIGIN + "?per_page=100&page=9"
        assert covci._next_url(f'<{last}>; rel="last"') is None  # no rel=next
        assert covci._next_url('<https://evil.example/x?page=2>; rel="next"') is None
        assert covci._next_url(None) is None
        assert covci._next_url("") is None

    def test_single_page_unchanged(self, monkeypatch):
        _serve({covci._API: _FakeResp([{"ghsa_id": "A"}])}, monkeypatch)
        assert [a["ghsa_id"] for a in covci._fetch_advisories()] == ["A"]

    def test_follows_pagination_and_concatenates(self, monkeypatch):
        page2 = covci._API_ORIGIN + "?per_page=100&page=2"
        _serve(
            {
                covci._API: _FakeResp(
                    [{"ghsa_id": "A"}], link=f'<{page2}>; rel="next"'
                ),
                page2: _FakeResp([{"ghsa_id": "B"}]),
            },
            monkeypatch,
        )
        assert [a["ghsa_id"] for a in covci._fetch_advisories()] == ["A", "B"]

    def test_off_origin_next_is_not_followed(self, monkeypatch):
        # An off-origin next link stops pagination -- the evil URL is never
        # fetched (_serve raises on any unexpected url), so we get page 1 only.
        evil = "https://evil.example.com/repos/nltk/nltk?page=2"
        _serve(
            {covci._API: _FakeResp([{"ghsa_id": "A"}], link=f'<{evil}>; rel="next"')},
            monkeypatch,
        )
        assert [a["ghsa_id"] for a in covci._fetch_advisories()] == ["A"]

    def test_page_cap_returns_none_not_partial(self, monkeypatch):
        # Every page advertises another on-origin next -> the cap is hit. The
        # list is not provably complete, so skip (None), never under-report.
        forever = covci._API_ORIGIN + "?per_page=100&page=2"

        def fake_urlopen(request, timeout=None):
            return _FakeResp([{"ghsa_id": "X"}], link=f'<{forever}>; rel="next"')

        monkeypatch.setattr(covci.urllib.request, "urlopen", fake_urlopen)
        assert covci._fetch_advisories() is None

    def test_fetch_error_returns_none(self, monkeypatch):
        def boom(request, timeout=None):
            raise OSError("network down")

        monkeypatch.setattr(covci.urllib.request, "urlopen", boom)
        assert covci._fetch_advisories() is None

    def test_oversized_body_returns_none(self, monkeypatch):
        # A body past the byte cap is refused (json never buffers it whole),
        # so the fetch is not trusted -> None -> skip.
        monkeypatch.setattr(covci, "_MAX_BYTES", 8)
        _serve({covci._API: _FakeResp([{"ghsa_id": "AAAAAAAAAA"}])}, monkeypatch)
        assert covci._fetch_advisories() is None


def test_dns_rebinding_probe_has_teeth():
    """Neuter the SSRF IP filter; the rebound link-local connect must be caught as
    VULNERABLE. The _resolve_hostname lru_cache is cleared so the restored run does
    not false-fail on stale sequencing."""
    import nltk.pathsec as pathsec

    probe = probes.PROBES["GHSA-3gqm-fcw5-w839"]
    real = pathsec._ip_is_forbidden
    try:
        pathsec._resolve_hostname.cache_clear()
        pathsec._ip_is_forbidden = lambda ip: False  # nothing is forbidden
        assert probe()[0] == probes.VULNERABLE
    finally:
        pathsec._ip_is_forbidden = real
        pathsec._resolve_hostname.cache_clear()
    assert probe()[0] == probes.FIXED


def test_ssrf_ip_filter_probe_has_teeth():
    """Allow every IP; all the loopback/metadata/mapped targets must pass the filter
    and the probe must flip to VULNERABLE."""
    import nltk.pathsec as pathsec

    probe = probes.PROBES["GHSA-qvv7-cg9c-w4x3"]
    real = pathsec._ip_is_forbidden
    try:
        pathsec._ip_is_forbidden = lambda ip: False
        assert probe()[0] == probes.VULNERABLE
    finally:
        pathsec._ip_is_forbidden = real
    assert probe()[0] == probes.FIXED


def test_dotted_name_probe_has_teeth():
    """Restore stock find_class (which walks dotted names at proto>=4); the dotted
    global must then be reconstructed and the probe flip to VULNERABLE."""
    import pickle

    from nltk.picklesec import AllowlistUnpickler

    probe = probes.PROBES["GHSA-4489-j4f3-2g8q"]
    real = AllowlistUnpickler.find_class
    try:
        AllowlistUnpickler.find_class = pickle.Unpickler.find_class
        assert probe()[0] == probes.VULNERABLE
    finally:
        AllowlistUnpickler.find_class = real
    assert probe()[0] == probes.FIXED


def test_pickle_denylist_fires_under_broad_allow():
    """Defense in depth: os.system is refused by the module denylist even when a
    caller mistakenly names 'os' in allowed_modules (not merely by an empty allow)."""
    import io
    import pickle

    import pytest

    from nltk.picklesec import allowlisted_pickle_load

    payload = b"cos\nsystem\n(t R."  # GLOBAL os.system, empty-tuple REDUCE
    with pytest.raises(pickle.UnpicklingError, match="denied module"):
        allowlisted_pickle_load(io.BytesIO(payload), allowed_modules=("os",))


def test_cyclic_index_probe_deadline_scales_with_the_control():
    """A loaded host that is slow to start a child must not be mistaken for the
    advisory's infinite loop: every cyclic run gets twenty times the wall time the
    acyclic control needed, never under the default, and a real loop still hangs
    at any deadline."""
    module = importlib.import_module(
        "nltk.test.unit.security_probes.ghsa_pcm8_fqjx_rvx8"
    )
    probe = probes.PROBES["GHSA-pcm8-fqjx-rvx8"]
    real_resolve, real_clock = module._resolve, module._clock
    seen = {}
    try:
        module._clock = iter([100.0, 107.0]).__next__  # the control took 7 s
        module._resolve = lambda shape, timeout=30: (
            seen.setdefault(shape, timeout),
            ("ok", "p1"),
        )[1]
        assert probe()[0] == probes.FIXED
        assert seen == {
            "acyclic": 30,
            "self": 140.0,
            "mutual": 140.0,
            "chain": 140.0,
            "diamond": 140.0,
        }, seen
        # a fast control keeps the default deadline
        seen.clear()
        module._clock = iter([0.0, 0.5]).__next__
        assert probe()[0] == probes.FIXED
        assert seen["self"] == 30.0
        # a control that cannot resolve makes the run inconclusive, never FIXED
        module._clock = iter([0.0, 1.0]).__next__
        module._resolve = lambda shape, timeout=30: ("error", "boom")
        assert probe()[0] == probes.STATIC
    finally:
        module._resolve, module._clock = real_resolve, real_clock


def test_cyclic_index_probe_reports_a_hang_as_vulnerable():
    """The advisory's regression manifests as an infinite loop, i.e. a subprocess
    that never returns. Simulate that: a hanging cyclic run with a healthy acyclic
    control must be VULNERABLE, and only a control that also hangs is STATIC."""
    module = importlib.import_module(
        "nltk.test.unit.security_probes.ghsa_pcm8_fqjx_rvx8"
    )
    probe = probes.PROBES["GHSA-pcm8-fqjx-rvx8"]
    real = module._resolve
    try:
        module._resolve = lambda shape, timeout=30: (
            ("ok", "p1") if shape == "acyclic" else ("hang", "timed out")
        )
        assert probe()[0] == probes.VULNERABLE
        # an overloaded host (control hangs too) must NOT be called a regression
        module._resolve = lambda shape, timeout=30: ("hang", "timed out")
        assert probe()[0] == probes.STATIC
    finally:
        module._resolve = real
    assert probe()[0] == probes.FIXED


def test_jvm_option_filter_probe_has_teeth(monkeypatch):
    """Neuter only the options filter; java()'s classpath and cmd guards stay live,
    so a flip to VULNERABLE proves the probe scores this filter and not a neighbour."""
    from nltk import internals

    probe = probes.PROBES["GHSA-m4rf-3fr8-xwx3"]
    assert probe()[0] == probes.FIXED

    monkeypatch.setattr(internals, "_validate_java_options", lambda opts: None)
    status, evidence = probe()
    assert status == probes.VULNERABLE, evidence
    # proof of injection is the command line that was about to run, not a count
    assert "-Xbootclasspath" in evidence

    monkeypatch.undo()
    assert probe()[0] == probes.FIXED


def test_r53h_front_mutation_probe_has_teeth():
    """Reintroduce the O(n) front removal (deque -> list.pop(0)-style reslice); the
    chomsky_normal_form scaling must go quadratic and flip the probe VULNERABLE."""
    import nltk.tree.transforms as transforms

    probe = probes.PROBES["GHSA-r53h-rw34-8h97"]
    assert probe()[0] == probes.FIXED

    class _FrontPopList(list):
        def popleft(self):
            # A Python-level reslice so the O(n) front removal is visible at test
            # sizes (list.pop(0) is a C memmove and hides the constant). The tail
            # is rebuilt three times so t_small clears scaling_ratio's 0.1s noise
            # floor with margin on a fast interpreter and the measured ratio is
            # the true quadratic, not the floored form (which sat within 1.3x of
            # the threshold and flipped FIXED on CPython 3.14.7 runners).
            head = self[0]
            for _ in range(3):
                rest = []
                for item in self[1:]:
                    rest.append(item)
            self[:] = rest
            return head

    real = transforms.deque
    try:
        transforms.deque = _FrontPopList
        assert probe()[0] == probes.VULNERABLE
    finally:
        transforms.deque = real
    assert probe()[0] == probes.FIXED


def test_f2h2_toolbox_probe_has_teeth(monkeypatch):
    """Lift MAX_TOOLBOX_DEPTH: the deep settings file parses and every helper
    walk overflows, and the probe must name each one."""
    import nltk.toolbox

    probe = probes.PROBES["GHSA-f2h2-f4fc-p978"]
    assert probe()[0] == probes.FIXED

    monkeypatch.setattr(nltk.toolbox, "MAX_TOOLBOX_DEPTH", 10**6)
    status, evidence = probe()
    assert status == probes.VULNERABLE, evidence
    assert "parse() accepted" in evidence
    assert evidence.count("RecursionError escaped") == 6, evidence


def _f2h2_regressed_to_settings_string(node, l, _depth=0, max_depth=None, **kwargs):
    """_to_settings_string as the first GHSA-f2h2 fix (0b6975377) left it: the
    child loop and the closing line dedented out of the non-leaf branch."""
    import nltk.toolbox

    if max_depth is None:
        max_depth = nltk.toolbox.MAX_TOOLBOX_DEPTH
    if _depth > max_depth:
        raise ValueError("Toolbox nesting depth exceeds MAX_TOOLBOX_DEPTH")
    tag = node.tag
    text = node.text
    if len(node) == 0:
        if text:
            l.append(f"\\{tag} {text}\n")
        else:
            l.append("\\%s\n" % tag)
    else:
        if text:
            l.append(f"\\+{tag} {text}\n")
        else:
            l.append("\\+%s\n" % tag)
    for n in node:
        _f2h2_regressed_to_settings_string(n, l, _depth + 1, max_depth, **kwargs)
    l.append("\\-%s\n" % tag)


def _f2h2_regressed_add_blank_lines(
    tree, blanks_before, blanks_between, _depth=0, max_depth=None
):
    """add_blank_lines as 0b6975377 left it: the try/except else moved under
    ``if len(elem)`` inside the handler (getiterator as it was then)."""
    import nltk.toolbox

    if max_depth is None:
        max_depth = nltk.toolbox.MAX_TOOLBOX_DEPTH
    if _depth > max_depth:
        raise ValueError("Toolbox nesting depth exceeds MAX_TOOLBOX_DEPTH")
    try:
        before = blanks_before[tree.tag]
        between = blanks_between[tree.tag]
    except KeyError:
        for elem in tree:
            if len(elem):
                _f2h2_regressed_add_blank_lines(
                    elem, blanks_before, blanks_between, _depth + 1, max_depth
                )
            else:
                last_elem = None
                for elem in tree:
                    tag = elem.tag
                    if last_elem is not None and last_elem.tag != tag:
                        if tag in before and last_elem is not None:
                            e = last_elem.getiterator()[-1]
                            e.text = (e.text or "") + "\n"
                    else:
                        if tag in between:
                            e = last_elem.getiterator()[-1]
                            e.text = (e.text or "") + "\n"
                    if len(elem):
                        _f2h2_regressed_add_blank_lines(
                            elem, blanks_before, blanks_between, _depth + 1, max_depth
                        )
                    last_elem = elem


@pytest.mark.parametrize(
    "name, regressed, expected",
    [
        (
            "_to_settings_string",
            _f2h2_regressed_to_settings_string,
            "to_settings_string output does not read back",
        ),
        (
            "add_blank_lines",
            _f2h2_regressed_add_blank_lines,
            "add_blank_lines fails on an ordinary tree",
        ),
    ],
)
def test_f2h2_toolbox_probe_catches_the_first_fix_regression(
    monkeypatch, name, regressed, expected
):
    """Put back each helper as the first fix left it: the bound still holds,
    so only the probe's ordinary tree leg can see it, and it must."""
    import nltk.toolbox

    probe = probes.PROBES["GHSA-f2h2-f4fc-p978"]
    monkeypatch.setattr(nltk.toolbox, name, regressed)
    status, evidence = probe()
    assert status == probes.VULNERABLE, evidence
    assert expected in evidence, evidence


def test_32p6_group_bomb_probe_has_teeth(monkeypatch):
    """Lift the capturing-group bound; the bomb must reach the engine and compile."""
    from nltk import redos

    probe = probes.PROBES["GHSA-32p6-cwhc-8r78"]
    assert probe()[0] == probes.FIXED

    monkeypatch.setattr(redos, "MAX_GROUP_COUNT", 10**9)
    status, evidence = probe()
    assert status == probes.VULNERABLE, evidence
    assert "compiled" in evidence


def _pre_fix_ccg_parser(compile=re.compile):
    """The CCG category parser as it stood before the cursor rewrite, copied
    verbatim: every step re-sliced the remaining tail and NEXTPRIM_RE and
    APP_RE captured it with a trailing (.*). Its regexes are compiled by
    ``compile`` (the standard library, as before they were routed through
    redos). Returns its augParseCategory."""
    from nltk.ccg import lexicon

    old_nextprim_re = compile(r"""([A-Za-z]+(?:\[[A-Za-z,]+\])?)(.*)""")
    old_app_re = compile(r"""([\\/])([.,_]?)([.,]?)(.*)""")
    old_prim_re = compile(r"""([A-Za-z]+)(\[[A-Za-z,]+\])?""")

    def old_matchBrackets(string, _depth=0, max_depth=None):
        if max_depth is None:
            max_depth = lexicon.MAX_PARSE_DEPTH
        if _depth > max_depth:
            raise ValueError("CCG nesting depth exceeds MAX_PARSE_DEPTH")
        rest = string[1:]
        inside = "("
        while rest != "" and not rest.startswith(")"):
            if rest.startswith("("):
                (part, rest) = old_matchBrackets(rest, _depth + 1, max_depth)
                inside = inside + part
            else:
                inside = inside + rest[0]
                rest = rest[1:]
        if rest.startswith(")"):
            return (inside + ")", rest[1:])
        raise AssertionError("Unmatched bracket in string '" + string + "'")

    def old_nextCategory(string, _depth=0, max_depth=None):
        if string.startswith("("):
            return old_matchBrackets(string, _depth, max_depth)
        return old_nextprim_re.match(string).groups()

    def old_augParseCategory(
        line, primitives, families, var=None, _depth=0, max_depth=None
    ):
        if max_depth is None:
            max_depth = lexicon.MAX_PARSE_DEPTH
        if _depth > max_depth:
            raise ValueError("CCG nesting depth exceeds MAX_PARSE_DEPTH")
        (cat_string, rest) = old_nextCategory(line, _depth, max_depth)
        if cat_string.startswith("("):
            (res, var) = old_augParseCategory(
                cat_string[1:-1], primitives, families, var, _depth + 1, max_depth
            )
        else:
            (res, var) = lexicon.parsePrimitiveCategory(
                old_prim_re.match(cat_string).groups(), primitives, families, var
            )
        while rest != "":
            app = old_app_re.match(rest).groups()
            direction = lexicon.parseApplication(app[0:3])
            rest = app[3]
            (cat_string, rest) = old_nextCategory(rest, _depth, max_depth)
            if cat_string.startswith("("):
                (arg, var) = old_augParseCategory(
                    cat_string[1:-1], primitives, families, var, _depth + 1, max_depth
                )
            else:
                (arg, var) = lexicon.parsePrimitiveCategory(
                    old_prim_re.match(cat_string).groups(),
                    primitives,
                    families,
                    var,
                )
            res = lexicon.FunctionalCategory(res, arg, direction)
        return (res, var)

    return old_augParseCategory


def _uncapped_ccg_parser():
    """The fixed cursor parser with only augParseCategory's MAX_PARSE_LEN
    refusal removed; matchBrackets keeps its own, which the probe's over-cap
    chain, carrying no bracket, never reaches."""
    from nltk.ccg import lexicon

    def uncapped_augParseCategory(
        line, primitives, families, var=None, _depth=0, max_depth=None
    ):
        if max_depth is None:
            max_depth = lexicon.MAX_PARSE_DEPTH
        if _depth > max_depth:
            raise ValueError("CCG nesting depth exceeds MAX_PARSE_DEPTH")
        n = len(line)
        (cat_string, pos) = lexicon.nextCategory(line, 0, _depth, max_depth)
        if cat_string.startswith("("):
            (res, var) = uncapped_augParseCategory(
                cat_string[1:-1], primitives, families, var, _depth + 1, max_depth
            )
        else:
            (res, var) = lexicon.parsePrimitiveCategory(
                lexicon.PRIM_RE.match(cat_string).groups(), primitives, families, var
            )
        while pos < n:
            m = lexicon.APP_RE.match(line, pos)
            if m is None:
                m.groups()
            direction = lexicon.parseApplication(m.group(1, 2, 3))
            pos = m.end()
            (cat_string, pos) = lexicon.nextCategory(line, pos, _depth, max_depth)
            if cat_string.startswith("("):
                (arg, var) = uncapped_augParseCategory(
                    cat_string[1:-1], primitives, families, var, _depth + 1, max_depth
                )
            else:
                (arg, var) = lexicon.parsePrimitiveCategory(
                    lexicon.PRIM_RE.match(cat_string).groups(),
                    primitives,
                    families,
                    var,
                )
            res = lexicon.FunctionalCategory(res, arg, direction)
        return (res, var)

    return uncapped_augParseCategory


def test_89p3_cap_removed_probe_has_teeth():
    """Only the cap removed: the probe must flip VULNERABLE through its cap leg."""
    from nltk.ccg import lexicon

    probe = probes.PROBES["GHSA-89p3-fcch-88ph"]
    assert probe()[0] == probes.FIXED

    real = lexicon.augParseCategory
    try:
        lexicon.augParseCategory = _uncapped_ccg_parser()
        status, evidence = probe()
        assert status == probes.VULNERABLE, evidence
        assert "not capped" in evidence, evidence
    finally:
        lexicon.augParseCategory = real
    assert probe()[0] == probes.FIXED


def test_89p3_tail_reslice_probe_has_teeth():
    """Only the linear parse removed: the pre-fix parser behind the cap it
    lacked, so the probe must flip VULNERABLE through its first scaling leg,
    the front-loaded chain, which read it at 9.5x to 18.5x on the hosted
    runners where the flat chain fell to 7.3x."""
    from nltk.ccg import lexicon

    probe = probes.PROBES["GHSA-89p3-fcch-88ph"]
    assert probe()[0] == probes.FIXED
    old_augParseCategory = _pre_fix_ccg_parser()

    def capped_old_augParseCategory(
        line, primitives, families, var=None, _depth=0, max_depth=None
    ):
        if len(line) > lexicon.MAX_PARSE_LEN:
            raise ValueError("CCG category length exceeds MAX_PARSE_LEN")
        return old_augParseCategory(line, primitives, families, var, _depth, max_depth)

    real = lexicon.augParseCategory
    try:
        lexicon.augParseCategory = capped_old_augParseCategory
        status, evidence = probe()
        assert status == probes.VULNERABLE, evidence
        assert "front-loaded" in evidence and "quadratic" in evidence, evidence
    finally:
        lexicon.augParseCategory = real
    assert probe()[0] == probes.FIXED


def test_scaling_ratio_counts_only_the_time_the_process_runs():
    """A run the runner deschedules must not deflate the ratio: here the small
    side does 0.12 s of CPU work and then sleeps 0.25 s beside it, which on the
    wall clock reads as a 1.3x ratio for a linear op (the way one stall halved
    the r53h teeth's 16x to 7.8x on a loaded macOS runner). Measured in process
    CPU time the op reads as the linear 4x it is."""
    import time

    def op(n):
        deadline = time.process_time() + n / 1_000_000
        while time.process_time() < deadline:
            pass
        if n == 120_000:
            time.sleep(0.25)

    ratio = _base.scaling_ratio(op, 120_000, 480_000)
    assert 3.0 <= ratio <= 5.5, ratio


def test_scaling_ratio_still_sees_a_sink_that_waits_instead_of_computing():
    """CPU time is blind to a sink that sleeps, blocks on I/O or waits on a
    child process: on CPU time alone an op that sleeps n squared read 0.0x.
    Such an op is judged on the wall clock and must still read quadratic.

    The sleeps are sized for a busy runner, not a quiet one: under xdist on
    the 3-core macOS runner every 30 ms sleep woke after about 115 ms and a
    16x op read 4.2x. With one sleep of s at the small size and 16 s at the
    big one, a late wake-up of o per call gives (16 s + o) / (s + o), so the
    0.3 s small sleep here still reads 8.5x when every wake-up is 0.3 s late.
    """
    import time

    def op(n):
        time.sleep(0.3 * (n / 1000) ** 2)

    ratio = _base.scaling_ratio(op, 1000, 4000)
    assert ratio >= _base.QUADRATIC_RATIO, ratio


def _neuter_relative_binary_guard(monkeypatch, modules):
    # put the pre-fix resolver back (plain find_binary honours an explicit
    # relative path) behind the given entry-point modules only
    from nltk import internals

    for module in modules:
        monkeypatch.setattr(module, "find_binary_absolute", internals.find_binary)


_RELATIVE_BINARY_MODULES = [
    ("nltk.inference.prover9", "config_prover9"),
    ("nltk.classify.megam", "config_megam"),
    ("nltk.classify.tadm", "config_tadm"),
    ("nltk.internals", "config_java"),
    ("nltk.tag.hunpos", "HunposTagger"),
]


def test_relative_binary_location_probe_has_teeth(monkeypatch):
    """Neuter the absolute-only resolver behind every entry point the probe
    covers: the probe must flip to VULNERABLE naming the tool and the CWD decoy
    it took, and recover on undo."""
    import importlib

    probe = probes.PROBES["GHSA-cc5r-64rf-75hg"]
    assert probe()[0] == probes.FIXED

    modules = [importlib.import_module(m) for m, _ in _RELATIVE_BINARY_MODULES]
    _neuter_relative_binary_guard(monkeypatch, modules)
    status, evidence = probe()
    assert status == probes.VULNERABLE, evidence
    assert "took the CWD-relative binary" in evidence

    monkeypatch.undo()
    assert probe()[0] == probes.FIXED


@pytest.mark.skipif(os.name != "posix", reason="POSIX ownership check")
def test_relative_binary_location_probe_world_writable_phase_has_teeth(monkeypatch):
    """Neuter the spawn-time ownership check only: the finder still refuses
    every relative form, so the probe must flip to VULNERABLE on its last
    phase, the launch of a JVM out of a world-writable directory."""
    from nltk import pathsec

    probe = probes.PROBES["GHSA-cc5r-64rf-75hg"]
    assert probe()[0] == probes.FIXED

    def permissive(target):
        real = os.path.realpath(target)
        return real if os.path.isfile(real) else None

    monkeypatch.setattr(pathsec, "resolve_trusted_executable", permissive)
    status, evidence = probe()
    assert status == probes.VULNERABLE, evidence
    assert "world-writable directory" in evidence and "PWNED" in evidence

    monkeypatch.undo()
    assert probe()[0] == probes.FIXED


def test_cj8f_xml_depth_probe_has_teeth(monkeypatch):
    """Lift both bounds; the per-tag path cost must scale quadratically in depth.

    With only the depth bound lifted the width bound still refuses the 32 KB
    path of the deep shape, so the probe stays FIXED (defence in depth)."""
    import nltk.corpus.reader.xmldocs as xmldocs

    probe = probes.PROBES["GHSA-cj8f-5fp3-6m88"]
    assert probe()[0] == probes.FIXED

    monkeypatch.setattr(xmldocs, "MAX_XML_DEPTH", 10**9)
    status, evidence = probe()
    assert status == probes.FIXED and "MAX_XML_PATH_LENGTH" in evidence, evidence

    monkeypatch.setattr(xmldocs, "MAX_XML_PATH_LENGTH", 10**9)
    status, evidence = probe()
    assert status == probes.VULNERABLE, evidence
    assert "no depth bound" in evidence
    # the path handed to the tagspec sums to d**2 characters: 16.0x for 4x depth
    assert "scales 16.0x" in evidence, evidence

    monkeypatch.undo()
    assert probe()[0] == probes.FIXED


def test_cj8f_xml_path_width_probe_has_teeth(monkeypatch):
    """Lift the width bound alone: the deep shape is still refused by depth, and
    the wide shape (400 deep, long names, many siblings) must read quadratic."""
    import nltk.corpus.reader.xmldocs as xmldocs

    probe = probes.PROBES["GHSA-cj8f-5fp3-6m88"]
    monkeypatch.setattr(xmldocs, "MAX_XML_PATH_LENGTH", 10**9)
    status, evidence = probe()
    assert status == probes.VULNERABLE, evidence
    assert "no path width bound" in evidence, evidence

    monkeypatch.undo()
    assert probe()[0] == probes.FIXED


def test_53pg_hypernym_walker_probe_has_teeth(monkeypatch):
    """Neuter the visit check; the cycle and the deep chain must recurse until
    RecursionError in every walker."""
    import nltk.corpus.reader.wordnet as wordnet

    probe = probes.PROBES["GHSA-53pg-5qp8-mhvr"]
    assert probe()[0] == probes.FIXED

    monkeypatch.setattr(wordnet, "_check_hypernym_visit", lambda synset, visited: None)
    status, evidence = probe()
    assert status == probes.VULNERABLE, evidence
    assert "RecursionError" in evidence

    monkeypatch.undo()
    assert probe()[0] == probes.FIXED


def test_ffr9_span_tokenize_probe_has_teeth(monkeypatch):
    """Reintroduce the O(n) front removal in both tokenizer engines; the quote
    restore must go quadratic and flip the probe."""
    import nltk.tokenize.destructive as destructive
    import nltk.tokenize.treebank as treebank

    probe = probes.PROBES["GHSA-ffr9-mgrr-wcvr"]
    assert probe()[0] == probes.FIXED

    class _FrontPopIterator:
        # The engines draw the matched quotes through iter()/next(); this
        # stand-in re-slices the list on every draw, two whole-list copies per
        # quote, so the O(n) front removal is visible at probe sizes.
        def __init__(self, items):
            self.items = list(items)

        def __iter__(self):
            return self

        def __next__(self):
            if not self.items:
                raise StopIteration
            head = self.items[0]
            self.items[:] = self.items[1:]
            return head

    monkeypatch.setattr(destructive, "iter", _FrontPopIterator, raising=False)
    monkeypatch.setattr(treebank, "iter", _FrontPopIterator, raising=False)
    status, evidence = probe()
    assert status == probes.VULNERABLE, evidence

    monkeypatch.undo()
    assert probe()[0] == probes.FIXED


def test_gpwc_legality_probe_has_teeth(monkeypatch):
    """A legal onset longer than any token defeats the saturation cut-off, so the
    onset is reversed on every iteration again (the pre-fix loop)."""
    from nltk.tokenize import LegalitySyllableTokenizer

    probe = probes.PROBES["GHSA-gpwc-27cw-rh9r"]
    assert probe()[0] == probes.FIXED

    real = LegalitySyllableTokenizer.find_legal_onsets

    def with_giant_onset(self, words):
        return real(self, words) | {"x" * 10**6}

    monkeypatch.setattr(
        LegalitySyllableTokenizer, "find_legal_onsets", with_giant_onset
    )
    status, evidence = probe()
    assert status == probes.VULNERABLE, evidence

    monkeypatch.undo()
    assert probe()[0] == probes.FIXED


def test_8fx7_stepping_parser_probe_has_teeth(monkeypatch):
    """Put back the pre-fix loop that drives step() with no deadline; the parse
    must run to completion past max_time and flip the probe."""
    from nltk.parse.recursivedescent import SteppingRecursiveDescentParser

    probe = probes.PROBES["GHSA-8fx7-8jr8-84rv"]
    assert probe()[0] == probes.FIXED

    def unbounded_parse(self, tokens):
        tokens = list(tokens)
        self.initialize(tokens)
        while self.step() is not None:
            pass
        return self.parses()

    monkeypatch.setattr(SteppingRecursiveDescentParser, "parse", unbounded_parse)
    status, evidence = probe()
    assert status == probes.VULNERABLE, evidence
    assert "no TimeoutError" in evidence

    monkeypatch.undo()
    assert probe()[0] == probes.FIXED


@pytest.mark.skipif(os.name != "posix", reason="the planted decoys are shell scripts")
def test_relative_binary_location_probe_sink_phase_has_teeth(monkeypatch):
    """The advisory's sink (phase 6), run on its own because the probe's earlier
    phases would flip first under the same neutering. With the pre-fix resolver
    behind config_prover9 the advisory's line configures ./prover9 verbatim:
    the phase must report the decoy HELD, and nothing may have run, because
    the POSIX spawn layer still refuses that relative spelling. With the same
    pre-fix resolver handing back the normalised absolute CWD path instead
    (what a caller's abspath() would make of it) the real spawn layer runs the
    same-user file: the phase must report it EXECUTED, from the marker the
    decoy writes. So the config-time gate is load-bearing. Recovers on undo."""
    from nltk import internals
    from nltk.inference import prover9 as prover9_module
    from nltk.test.unit.security_probes import ghsa_cc5r_64rf_75hg as cc5r

    assert cc5r._sink_alone()[0] == probes.FIXED

    _neuter_relative_binary_guard(monkeypatch, (prover9_module,))
    status, evidence = cc5r._sink_alone()
    assert status == probes.VULNERABLE, evidence
    assert evidence.startswith("Prover9.prove() after config_prover9('./')"), evidence
    assert "held the CWD decoy './prover9'" in evidence, evidence
    assert "executed" not in evidence, evidence

    def absolutised(name, path_to_bin=None, **kwargs):
        return os.path.abspath(internals.find_binary(name, path_to_bin, **kwargs))

    monkeypatch.setattr(prover9_module, "find_binary_absolute", absolutised)
    status, evidence = cc5r._sink_alone()
    assert status == probes.VULNERABLE, evidence
    assert evidence.startswith("Prover9.prove() after config_prover9('./')"), evidence
    assert "executed the CWD decoy" in evidence, evidence
    assert evidence.rstrip("'").endswith(os.sep + "prover9"), evidence

    monkeypatch.undo()
    assert cc5r._sink_alone()[0] == probes.FIXED
    assert (
        "sinks never held or executed a decoy"
        in probes.PROBES["GHSA-cc5r-64rf-75hg"]()[1]
    )


@pytest.mark.parametrize("modname, label", _RELATIVE_BINARY_MODULES)
def test_relative_binary_location_probe_covers_each_tool(monkeypatch, modname, label):
    # neuter one tool's resolver only (each module binds it by name): the
    # evidence must name exactly that tool, so the probe scores every entry point
    import importlib

    probe = probes.PROBES["GHSA-cc5r-64rf-75hg"]
    _neuter_relative_binary_guard(monkeypatch, (importlib.import_module(modname),))
    status, evidence = probe()
    assert status == probes.VULNERABLE, evidence
    assert evidence.startswith(label + "("), evidence


def _skip_if_static(probe):
    import pytest

    status = probe()[0]
    if status == probes.STATIC:
        pytest.skip("probe is STATIC on this platform (guard inactive)")
    return status


def test_7mxv_java_untrusted_exec_probe_has_teeth():
    """Make the trusted-exec check accept any binary; java() then runs the planted
    untrusted binary instead of refusing it, flipping the probe VULNERABLE. The
    check is pathsec's own, reached through spawn_trusted, so that is where it
    is neutered."""
    import nltk.pathsec as pathsec

    probe = probes.PROBES["GHSA-7mxv-7h3q-9324"]
    assert _skip_if_static(probe) == probes.FIXED

    real = pathsec.resolve_trusted_executable
    try:
        pathsec.resolve_trusted_executable = lambda target: target
        status, evidence = probe()
        assert status == probes.VULNERABLE, evidence
        assert "executed the planted untrusted binary" in evidence, evidence
    finally:
        pathsec.resolve_trusted_executable = real
    assert probe()[0] == probes.FIXED


def _stdlib_zipfile_follows_hardlink():
    """True if the RAW stdlib extractor writes through a pre-planted hardlink.

    Runs pure ``zipfile`` with no nltk code involved, so it detects an
    interpreter whose own extractor has been hardened (CPython backports); the
    wr3g teeth then have no vulnerable extractor to regress to and must skip
    rather than fail. Any error here reports False, which keeps the teeth
    assertion in force (fail closed)."""
    import zipfile

    box = tempfile.mkdtemp()
    try:
        root = os.path.join(box, "root")
        os.makedirs(root)
        secret = os.path.join(box, "secret")
        with open(secret, "wb") as fh:
            fh.write(b"ORIG")
        planted = os.path.join(root, "evil.txt")
        try:
            os.link(secret, planted)
        except OSError:
            return False
        zip_path = os.path.join(box, "p.zip")
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("evil.txt", b"PAYLOAD")
        try:
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(root)
        except Exception:
            return False
        with open(secret, "rb") as fh:
            return b"PAYLOAD" in fh.read()
    finally:
        shutil.rmtree(box, ignore_errors=True)


def test_wr3g_zip_hardlink_probe_has_teeth():
    """Swap the hardened extractor for the stdlib one; on an interpreter whose
    stdlib still follows hardlinks the member write escapes through the planted
    link and the probe flips. On a hardened stdlib (behaviour-probed, never
    version-sniffed) there is nothing vulnerable to regress to, so skip."""
    import zipfile

    import pytest

    import nltk.pathsec as pathsec

    probe = probes.PROBES["GHSA-wr3g-j6qj-xpgh"]
    assert _skip_if_static(probe) == probes.FIXED

    real = pathsec.ZipFile._extract_member
    try:
        pathsec.ZipFile._extract_member = zipfile.ZipFile._extract_member
        status, detail = probe()[:2]
        if status != probes.VULNERABLE and not _stdlib_zipfile_follows_hardlink():
            pytest.skip(
                "stdlib zipfile itself refuses the hardlink write on this "
                "interpreter; no vulnerable extractor to regress to"
            )
        # the probe's own detail string names which branch produced the verdict,
        # which is the forensic difference between a broken swap, a refusal from
        # an unswapped pathsec layer, and a write that silently did not escape
        assert status == probes.VULNERABLE, (
            f"swapped-in stdlib extractor did not flip the probe: "
            f"status={status!r} detail={detail!r}"
        )
    finally:
        pathsec.ZipFile._extract_member = real
    assert probe()[0] == probes.FIXED


@pytest.mark.parametrize("ghsa", ["GHSA-j8g8-j4j7-8j54", "GHSA-q4c8-9gwf-255x"])
def test_readline_reparse_probe_has_teeth(ghsa, monkeypatch):
    """Report a line boundary in every block; readline then re-splits the whole
    growing buffer each pass (the pre-fix O(n^2)) and the probe flips.

    develop gates the re-split on ``_has_line_boundary`` (the timed regex is
    gone since #3938). GHSA-q4c8 is a second advisory on the same sink whose
    probe is the GHSA-j8g8 measurement, so each registered id must flip here.
    """
    import nltk.data as data

    probe = probes.PROBES[ghsa]
    assert probe()[0] == probes.FIXED

    monkeypatch.setattr(data, "_has_line_boundary", lambda text: True)
    status, detail = probe()
    assert status == probes.VULNERABLE, detail  # the measured ratio, for the CI log
    monkeypatch.undo()
    assert probe()[0] == probes.FIXED


@pytest.mark.parametrize("sub", ["pos", "psd"])
def test_qg35_ycoe_subdir_symlink_probe_has_teeth(sub: str) -> None:
    """Turn off the YCOE scoped check for one subdir. The global sandbox lets
    that subdir's link into the sibling corpus through, so the probe has to flip
    on it. Run once per subdir so each link has to reach its sink."""
    import nltk.corpus.reader.ycoe as ycoe

    probe: Callable[[], tuple[str, str]] = probes.PROBES["GHSA-qg35-44qx-7vrr"]
    assert _skip_if_static(probe) == probes.FIXED

    real: Callable[..., None] = ycoe.validate_path

    def skip_one(path: str, *args: object, **kwargs: object) -> None:
        if os.path.basename(path) == sub:
            return None
        return real(path, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ycoe, "validate_path", skip_one)
        status, detail = probe()
    assert status == probes.VULNERABLE, detail
    assert detail.startswith(sub), detail
    assert probe()[0] == probes.FIXED


def test_w674_corpus_view_size_probe_has_teeth() -> None:
    """Drop the containment check ahead of the constructor's stat. The view then
    sizes the outside file and the probe must flip."""
    # ``import nltk.corpus.reader.util as m`` binds nltk.tokenize.util instead
    view_util: types.ModuleType = importlib.import_module("nltk.corpus.reader.util")
    probe: Callable[[], tuple[str, str]] = probes.PROBES["GHSA-w674-vqhw-g3pg"]
    assert _skip_if_static(probe) == probes.FIXED

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(view_util, "validate_path", lambda *args, **kwargs: None)
        status, detail = probe()
    assert status == probes.VULNERABLE, detail
    assert "sized" in detail, detail
    assert probe()[0] == probes.FIXED


def test_w674_corpus_view_existence_oracle_probe_has_teeth() -> None:
    """Stat the fileid before the real check. Nothing gets sized, but a missing
    outside path now fails construction and a present one doesn't, so the probe
    has to report the oracle."""
    view_util: types.ModuleType = importlib.import_module("nltk.corpus.reader.util")
    probe: Callable[[], tuple[str, str]] = probes.PROBES["GHSA-w674-vqhw-g3pg"]
    assert _skip_if_static(probe) == probes.FIXED

    real: Callable[..., None] = view_util.validate_path

    def stat_first(path: str, *args: object, **kwargs: object) -> None:
        os.stat(path)
        return real(path, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(view_util, "validate_path", stat_first)
        status, detail = probe()
    assert status == probes.VULNERABLE, detail
    assert "existence oracle" in detail, detail
    assert probe()[0] == probes.FIXED


def test_numpy_loader_probe_has_teeth(monkeypatch):
    """Make the allowlist loader permissive; the probe must flip VULNERABLE.

    The probe only reports FIXED when the loader raises UnpicklingError; any
    other outcome means the submodule sink was reached, which is exactly what
    the teeth test has to prove the probe catches.
    """
    module = importlib.import_module(
        "nltk.test.unit.security_probes.ghsa_c59x_vh6j_3w8v"
    )
    probe = probes.PROBES["GHSA-c59x-vh6j-3w8v"]
    assert probe()[0] == probes.FIXED

    monkeypatch.setattr(module, "allowlisted_pickle_load", lambda *a, **k: None)
    status, evidence = probe()
    assert status == probes.VULNERABLE, evidence
    assert "Submodule sink" in evidence, evidence

    monkeypatch.undo()
    assert probe()[0] == probes.FIXED


def test_java_jar_probe_has_teeth(monkeypatch):
    """Neuter the -jar refusal only; the probe's first attack must flip.

    The probe's -jar and @argfile checks are independent: patching java so the
    -jar call returns cleanly while @argfile still refuses proves the first
    check is load-bearing on its own.
    """
    module = importlib.import_module(
        "nltk.test.unit.security_probes.ghsa_x8q7_6c7m_52gw"
    )
    probe = probes.PROBES["GHSA-x8q7-6c7m-52gw"]
    assert probe()[0] == probes.FIXED

    def fake_java(cmd=None, classpath=None, **kwargs):
        if cmd and cmd[0] == "-jar":
            return None  # simulate unguarded launch
        raise ValueError("blocked")

    monkeypatch.setattr(module, "java", fake_java)
    status, evidence = probe()
    assert status == probes.VULNERABLE, evidence
    assert "-jar" in evidence, evidence

    monkeypatch.undo()
    assert probe()[0] == probes.FIXED


def test_java_argfile_probe_has_teeth(monkeypatch):
    """Neuter the @argfile refusal only; the probe's second attack must flip."""
    module = importlib.import_module(
        "nltk.test.unit.security_probes.ghsa_x8q7_6c7m_52gw"
    )
    probe = probes.PROBES["GHSA-x8q7-6c7m-52gw"]
    assert probe()[0] == probes.FIXED

    def fake_java(cmd=None, classpath=None, **kwargs):
        if cmd and cmd[0] == "-jar":
            raise ValueError("blocked -jar")
        if any(isinstance(t, str) and t.startswith("@") for t in (cmd or [])):
            return None  # simulate unguarded launch
        raise ValueError("blocked")

    monkeypatch.setattr(module, "java", fake_java)
    status, evidence = probe()
    assert status == probes.VULNERABLE, evidence
    assert "@argfile" in evidence, evidence

    monkeypatch.undo()
    assert probe()[0] == probes.FIXED


def test_depth_probe_rejects_unrelated_valueerror(monkeypatch):
    """Any ValueError is not FIXED; only the depth guard's message is."""
    from nltk.parse.dependencygraph import DependencyGraph

    probe = probes.PROBES["GHSA-rh8m-wqhc-qmrf"]
    assert probe()[0] == probes.FIXED

    def boom(self):
        raise ValueError("disconnected fragment")

    monkeypatch.setattr(DependencyGraph, "tree", boom)
    status, evidence = probe()
    assert status == probes.VULNERABLE, evidence
    assert "Unexpected ValueError" in evidence, evidence

    monkeypatch.undo()
    assert probe()[0] == probes.FIXED


def test_depth_probe_accepts_the_depth_guard(monkeypatch):
    """The guard's own ValueError (with MAX_DEPTH) is FIXED."""
    from nltk.parse.dependencygraph import DependencyGraph

    probe = probes.PROBES["GHSA-rh8m-wqhc-qmrf"]

    def boom(self):
        raise ValueError("DependencyGraph._tree() exceeded MAX_DEPTH=64.")

    monkeypatch.setattr(DependencyGraph, "tree", boom)
    status, evidence = probe()
    assert status == probes.FIXED, evidence
    assert "MAX_DEPTH" in evidence, evidence

    monkeypatch.undo()
    assert probe()[0] == probes.FIXED
