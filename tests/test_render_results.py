import json
import re
import sys

import evaluate as ev
import pytest
import render_results as rr
from test_evaluate import A, C_KOTAK, D_PERSON, TRAIN, cat_row, fake_llm, make

BEFORE = "# Title\r\n\r\nSome intro with unicode: ₹450 and trailing spaces   \r\n\r\n"
AFTER = "\r\n\r\n## Later section\r\n```\r\ncode\r\n```\r\nno newline at the end"


def readme(inner="OLD"):
    return f"{BEFORE}{rr.START}{inner}{rr.END}{AFTER}"


def results_json(llm=False, prices=(None, None)):
    """A results dict from the real evaluate() on a tiny labeled set, with the LLM fake or off."""
    import tempfile
    from pathlib import Path

    from tracker.schema import write_labeled

    rows = [A, C_KOTAK, D_PERSON, *TRAIN, cat_row("k1", "Nykaa", "Shopping", "correction"), cat_row("t9", "Nykaa", "Shopping", "test")]
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "labeled.csv"
        write_labeled(path, rows)
        fb = fake_llm([A, C_KOTAK, D_PERSON, rows[-1]], [C_KOTAK], tokens=(1234, 56)) if llm else ev.LLMFallback(None)
        results, _ = ev.evaluate([path], fb, make, prices)
    return json.loads(json.dumps(results))


@pytest.fixture(scope="module")
def off():
    return results_json()


@pytest.fixture(scope="module")
def on():
    # the fake client answers llm_only for every test row, then hybrid for the one the parsers cannot read
    return results_json(llm=True, prices=(3.0, 15.0))


# splicing

def test_only_the_text_between_the_markers_changes():
    original = readme()
    out = rr.splice(original, "NEW BLOCK")
    assert out.startswith(BEFORE + rr.START) and out.endswith(rr.END + AFTER)
    assert "OLD" not in out and "NEW BLOCK" in out
    head, tail = out.split(rr.START)[0], out.split(rr.END)[1]
    assert head == BEFORE and tail == AFTER


def test_splicing_twice_gives_the_same_text():
    once = rr.splice(readme(), "BLOCK")
    assert rr.splice(once, "BLOCK") == once


def test_adjacent_markers_work():
    out = rr.splice(f"a\n{rr.START}{rr.END}\nb\n", "X")
    assert out.startswith(f"a\n{rr.START}") and out.endswith(f"{rr.END}\nb\n") and "X" in out


@pytest.mark.parametrize(
    "text",
    ["no markers", f"{rr.START} only start", f"only end {rr.END}", f"{rr.END} reversed {rr.START}",
     f"{rr.START}{rr.END}{rr.START}{rr.END}"],
)
def test_wrong_markers_are_an_error_and_nothing_is_guessed(text):
    with pytest.raises(ValueError):
        rr.splice(text, "X")


def test_the_cli_leaves_the_rest_of_the_readme_byte_for_byte(tmp_path, monkeypatch, off):
    (tmp_path / "results.json").write_text(json.dumps(off))
    path = tmp_path / "README.md"
    path.write_bytes(readme().encode())
    monkeypatch.setattr(sys, "argv", ["render_results.py", "--results", str(tmp_path / "results.json"), "--readme", str(path)])
    rr.main()
    out = path.read_bytes().decode()
    assert out.split(rr.START)[0] == BEFORE and out.split(rr.END)[1] == AFTER
    assert "| regex only |" in out and "OLD" not in out
    first = path.read_bytes()
    rr.main()
    assert path.read_bytes() == first  # running it again changes nothing


def test_the_cli_refuses_a_readme_without_markers_and_does_not_touch_it(tmp_path, monkeypatch, off):
    (tmp_path / "results.json").write_text(json.dumps(off))
    path = tmp_path / "README.md"
    path.write_text("# no markers here\n")
    monkeypatch.setattr(sys, "argv", ["render_results.py", "--results", str(tmp_path / "results.json"), "--readme", str(path)])
    with pytest.raises(SystemExit) as e:
        rr.main()
    assert e.value.code != 0 and path.read_text() == "# no markers here\n"


def test_the_shipped_readme_has_the_markers():
    text = (rr.ROOT / "README.md").read_text(encoding="utf-8")
    assert text.count(rr.START) == 1 and text.count(rr.END) == 1


# what the table says

def test_llm_rows_say_not_run_when_the_llm_is_off(off):
    block = rr.render(off)
    llm_rows = [l for l in block.splitlines() if l.startswith("| LLM only") or l.startswith("| hybrid")]
    assert llm_rows and all("not run (LLM not configured)" in l for l in llm_rows)
    assert "LLM: not run" not in block and "LLM: disabled" in block


def test_real_rows_say_n_equals_0_not_measured(off):
    assert "| regex only | real | n=0, not measured |" in rr.render(off)


def test_a_measured_llm_run_is_rendered_with_counts_cost_and_paths(on):
    block = rr.render(on)
    assert "not run (LLM not configured)" not in block
    assert "read by the LLM fallback" in block and "hybrid (regex, then LLM)" in block
    assert "live" in block and "$" in block


def test_every_extraction_row_shows_its_sample_size(off, on):
    for res in (off, on):
        for line in rr.render(res).splitlines():
            if line.startswith("| regex only") or line.startswith("| hybrid") or line.startswith("| LLM only"):
                assert "not run" in line or re.search(r"\(\d+/\d+\)|n=0|\d+ messages", line), line


def numbers_in(text):
    return set(re.findall(r"\d+(?:\.\d+)?", text))


def allowed_numbers(results):
    """Every number that appears in results.json, in the formats the renderer uses."""
    allowed = set()

    def visit(x):
        if isinstance(x, dict):
            for v in x.values():
                visit(v)
        elif isinstance(x, list):
            for v in x:
                visit(v)
        elif isinstance(x, str):
            allowed.update(numbers_in(x))
        elif isinstance(x, bool) or x is None:
            pass
        elif isinstance(x, int):
            allowed.add(str(x))
        elif isinstance(x, float):
            allowed.update({f"{x:.2f}", f"{x:.1f}", f"{x:.4f}", f"{x * 100:.1f}", f"{x * 1000:.2f}", f"{x:.0f}"})

    visit(results)
    return allowed


@pytest.mark.parametrize("which", ["off", "on"])
def test_every_number_in_the_table_comes_from_results_json(which, request):
    results = request.getfixturevalue(which)
    block = rr.render(results)
    allowed = allowed_numbers(results)
    stray = {n for n in numbers_in(block) if n not in allowed}
    assert stray == set()


def test_a_changed_value_in_the_json_changes_the_table_and_nothing_is_cached(off):
    changed = json.loads(json.dumps(off))
    c = changed["extraction"]["regex_only"]["overall"]["overall"]
    c["correct"], c["n"], c["value"] = 7, 9, 7 / 9
    assert "77.8% (7/9)" in rr.render(changed) and "77.8% (7/9)" not in rr.render(off)


def test_rendering_is_deterministic(off):
    assert rr.render(off) == rr.render(off)


def test_the_shipped_readme_block_matches_the_shipped_results():
    results = json.loads((rr.ROOT / "results" / "results.json").read_text())
    text = (rr.ROOT / "README.md").read_text(encoding="utf-8")
    assert rr.splice(text, rr.render(results)) == text  # the README was rendered from results.json as it is now


def test_the_number_check_would_catch_a_number_that_is_not_in_the_json(off):
    block = rr.render(off)
    assert numbers_in(block)  # the check is not vacuous
    assert numbers_in(block + " 999.9") - allowed_numbers(off) == {"999.9"}
