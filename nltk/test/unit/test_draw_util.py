"""Unit tests for nltk.draw.util."""

import pytest

pytest.importorskip("tkinter")

from nltk.draw.util import MutableOptionMenu


def test_mutable_option_menu_returns_its_menu():
    # Skip __init__, which needs a display.
    widget = MutableOptionMenu.__new__(MutableOptionMenu)
    widget._menu = menu = object()

    assert widget["menu"] is menu
