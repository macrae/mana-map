"""The free text after a command's flags reaches `rest` (2026-12-16: `queue capture --deck S
--source sean "<text>"`, the form the docs give, was refused as unrecognized arguments)."""
import pytest

from manamap import cli


def test_free_text_after_the_flags_reaches_rest():
    args = cli.parse(["pilot", "queue", "capture", "--deck", "meren-recursion", "--source", "sean",
                      "Harrow for Zulaport Cutthroat?"])
    assert args.rest == ["Harrow for Zulaport Cutthroat?"]
    assert args.deck == "meren-recursion" and args.source == "sean"


def test_text_before_the_flags_still_works_and_an_unknown_flag_is_still_refused():
    args = cli.parse(["pilot", "queue", "capture", "the words", "--deck", "gishath",
                      "--source", "sean"])
    assert args.rest == ["the words"]
    with pytest.raises(SystemExit):
        cli.parse(["pilot", "queue", "list", "--no-such-flag"])
