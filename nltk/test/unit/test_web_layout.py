# Natural Language Toolkit: Sphinx web layout and language configuration tests
#
# Copyright (C) 2001-2026 NLTK Project
# URL: <https://www.nltk.org/>
# For license information, see LICENSE.TXT

"""Regression tests for the NLTK website Sphinx configuration and layout.

Regression test for https://github.com/nltk/nltk/issues/4059:
``web/conf.py`` left ``language`` commented out and ``nltk_theme/layout.html``
omitted the opening ``<html>`` tag, so generated pages had no ``lang``
attribute on the root HTML element.
"""

import ast
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

_WEB = Path(__file__).resolve().parents[3] / "web"


class _TagRecorder(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))


def _web_dir():
    if not _WEB.is_dir():
        pytest.skip("web directory not present in this checkout")
    return _WEB


def _top_level_assignments(conf_path):
    tree = ast.parse(conf_path.read_text(encoding="utf-8"), filename=str(conf_path))
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    values[target.id] = value
    return values


def test_web_conf_sets_language_and_templates_path():
    """``web/conf.py`` configures a non-empty language and ``_templates``."""
    web_dir = _web_dir()
    assignments = _top_level_assignments(web_dir / "conf.py")

    assert assignments.get("language") == "en"
    assert "_templates" in assignments.get("templates_path", [])


def test_web_layout_template_has_html_lang_opening_tag():
    """``web/_templates/layout.html`` emits ``<html lang=...>`` before ``<head>``."""
    web_dir = _web_dir()
    layout_path = web_dir / "_templates" / "layout.html"
    assert layout_path.is_file(), f"missing template override: {layout_path}"

    source = layout_path.read_text(encoding="utf-8")
    markup = re.sub(r"\{#.*?#\}", "", source, flags=re.DOTALL)
    match = re.search(r"<html\b([^>]*)>", markup)
    assert match is not None, "opening <html> tag missing from layout.html"

    head_pos = markup.find("<head>")
    assert head_pos != -1, "<head> tag missing from layout.html"
    assert match.start() < head_pos

    attrs_fragment = match.group(1)
    assert 'lang="' in attrs_fragment and "language" in attrs_fragment
    assert "</html>" in markup


def test_web_layout_renders_lang_with_jinja2():
    """When Jinja2 is installed, rendering ``layout.html`` sets ``<html lang='en'>``."""
    jinja2 = pytest.importorskip("jinja2")
    web_dir = _web_dir()
    templates_dir = web_dir / "_templates"
    source = (templates_dir / "layout.html").read_text(encoding="utf-8")

    env = jinja2.Environment()
    # Stub Sphinx template helpers and included partial templates so layout.html
    # renders standalone without needing the full Sphinx build environment.
    env.loader = jinja2.DictLoader(
        {
            "layout.html": source,
            "searchinput.html": "",
            "menu.html": "",
            "footer.html": "",
        }
    )
    template = env.get_template("layout.html")
    ctx = {
        "project": "NLTK",
        "title": "Home",
        "titlesuffix": "",
        "metatags": "",
        "favicon_url": "",
        "hasdoc": lambda _name: False,
        "pathto": lambda target, *_args: target,
        "_": lambda text: text,
        "script_files": [],
        "logo": "",
        "master_doc": "index",
        "READTHEDOCS": False,
    }

    rendered_en = template.render(**ctx, language="en")
    parser_en = _TagRecorder()
    parser_en.feed(rendered_en)
    assert parser_en.tags[0] == ("html", {"lang": "en"})

    rendered_none = template.render(**ctx, language=None)
    parser_none = _TagRecorder()
    parser_none.feed(rendered_none)
    assert parser_none.tags[0] == ("html", {})
