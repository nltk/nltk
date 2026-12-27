"""Grammar files of the chunkparser and chartparser apps are UTF-8 (issue #4109)."""

import builtins
from unittest.mock import MagicMock

import pytest

pytest.importorskip("tkinter")

from nltk import CFG
from nltk.app import chartparser_app, chunkparser_app


@pytest.fixture(autouse=True)
def cp932_default_encoding(monkeypatch):
    """Make ``open()`` in both apps default to cp932, which cannot encode é."""

    def cp932_open(file, mode="r", *args, **kwargs):
        if "b" not in mode:
            kwargs.setdefault("encoding", "cp932")
        return builtins.open(file, mode, *args, **kwargs)

    for module in (chartparser_app, chunkparser_app):
        monkeypatch.setattr(module, "open", cp932_open, raising=False)


def _chunk_app(grammar):
    app = MagicMock(_history=[], chunker=None, devset_name="treebank", grammar=grammar)
    app.SAVE_GRAMMAR_TEMPLATE = chunkparser_app.RegexpChunkApp.SAVE_GRAMMAR_TEMPLATE
    return app


def test_chunkparser_grammar_round_trip(tmp_path):
    path = str(tmp_path / "grammar.chunk")
    grammar = "NP: {<DT>?<NN>}  # café"
    app = _chunk_app(grammar)

    chunkparser_app.RegexpChunkApp.save_grammar(app, path)
    chunkparser_app.RegexpChunkApp.load_grammar(app, path)

    app.grammarbox.insert.assert_called_once_with("1.0", grammar + "\n")


def test_chunkparser_history_is_saved_as_utf8(tmp_path):
    path = tmp_path / "history.txt"
    app = _chunk_app("")
    app._history = [("NP: {<NN>}  # café", 0.5, 0.5, 0.5)]

    chunkparser_app.RegexpChunkApp.save_history(app, str(path))

    assert "café" in path.read_text(encoding="utf-8")


def test_chartparser_grammar_round_trip(tmp_path, monkeypatch):
    path = str(tmp_path / "grammar.cfg")
    grammar = CFG.fromstring("S -> 'café'")
    showerror = MagicMock()
    monkeypatch.setattr(chartparser_app, "asksaveasfilename", lambda **kw: path)
    monkeypatch.setattr(chartparser_app, "askopenfilename", lambda **kw: path)
    monkeypatch.setattr(chartparser_app, "showerror", showerror)
    app = MagicMock(_grammar=grammar)

    chartparser_app.ChartParserApp.save_grammar(app)
    chartparser_app.ChartParserApp.load_grammar(app)

    showerror.assert_not_called()
    (loaded,), _ = app.set_grammar.call_args
    assert loaded.productions() == grammar.productions()
