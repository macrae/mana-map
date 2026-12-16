"""Restamp settles to a fixed point (2026-12-16): a composed file that reads one written
after it in the same pass was left behind by a single pass, and the preflight failed again
right after a restamp."""
from manamap.pilot import restamp


def test_a_stamp_that_reads_a_later_one_is_current_after_one_restamp(tmp_path):
    a, b = tmp_path / "info.json", tmp_path / "fleet.json"
    b.write_text("old")
    a.write_text("x")
    jobs = [(a, lambda: a.write_text("sees " + b.read_text())),   # reads b, written later
            (b, lambda: b.write_text("new"))]
    changed, _ = restamp.settle(jobs)
    assert a.read_text() == "sees new" and set(changed) == {a, b}
    assert restamp.settle(jobs) == ([], [])                         # a second run moves nothing


def test_a_check_restores_the_original_bytes(tmp_path):
    a = tmp_path / "info.json"
    a.write_text("old")
    _, restore = restamp.settle([(a, lambda: a.write_text("new"))], check=True)
    assert restore == [(a, b"old")]
