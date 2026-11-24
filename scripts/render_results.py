"""Turn results/results.json into markdown and put it in the README.

Only the text between <!-- results:start --> and <!-- results:end --> is replaced.
Everything else in the README is left byte for byte as it was. Every number in the
block is read from results.json (a count, a sample size, a value formatted as a
percentage, or a measured time); none is typed here. A figure that was not measured
says why, using the status text in the json.

  python scripts/render_results.py [--results results/results.json] [--readme README.md]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
START, END = "<!-- results:start -->", "<!-- results:end -->"

FIELD_LABELS = (("amount", "amount"), ("date", "date"), ("merchant", "merchant"), ("txn_type", "type"), ("upi_ref", "reference"))
MODE_LABELS = (("regex_only", "regex only"), ("llm_only", "LLM only"), ("hybrid", "hybrid (regex, then LLM)"))


def pct(c: dict) -> str:
    """A cell as text: percentage with the counts behind it, or why there is no figure."""
    if c["n"] == 0:
        return "n=0, not measured"
    return f"{c['value'] * 100:.1f}% ({c['correct']}/{c['n']})"


def count(c: dict) -> str:
    return f"{c['correct']} of {c['n']}" if c["n"] else "n=0, not measured"


def table(header: list[str], rows: list[list[str]]) -> str:
    line = lambda cells: "| " + " | ".join(cells) + " |"  # noqa: E731
    return "\n".join([line(header), line(["---"] * len(header)), *map(line, rows)])


def latency_text(lat: dict | None) -> str:
    if not lat or lat["status"] != "measured":
        return lat["status"] if lat else "not measured"
    if "mean_ms" in lat:
        return f"mean {lat['mean_ms']:.2f} ms, median {lat['median_ms']:.2f} ms (n={lat['n']})"
    return f"mean {lat['mean_s']:.2f} s per call (n={lat['n']})"


def cost_text(cost: dict | None) -> str:
    if not cost or cost["status"] != "measured":
        return cost["status"] if cost else "not measured"
    text = f"${cost['usd']:.4f} (n={cost['n']})"
    return text + (f", {cost['note']}" if "note" in cost else "")


def extraction_tables(ex: dict) -> list[str]:
    head, fields, source, path = [], [], [], []
    for key, label in MODE_LABELS:
        m = ex[key]
        if m["status"] != "measured":
            head.append([label] + [m["status"]] * 5)
            fields.append([label] + [m["status"]] * 5)
            source += [[label, s, m["status"]] for s in ("synthetic", "real")]
            continue
        usage = m.get("usage")
        calls = f"{usage['endpoint_calls']} live, {usage['cache_hits']} cached" if usage else "none"
        head.append([
            label, pct(m["overall"]["overall"]), pct(m["overall"]["handled"]),
            latency_text(m.get("latency") if key != "llm_only" else usage["latency"]),
            calls, cost_text(m["cost"] if "cost" in m else usage["cost"]),
        ])
        fields.append([label] + [pct(m["overall"][f]) for f, _ in FIELD_LABELS])
        source += [[label, s, pct(m["by_source"][s]["overall"])] for s in ("synthetic", "real")]
        if "by_path" in m:
            path += [
                ["read by the regex parsers", pct(m["by_path"]["regex"]["overall"])],
                ["read by the LLM fallback", pct(m["by_path"]["llm"]["overall"])],
                ["not read by either", f"{m['by_path']['unhandled']['n']} messages"],
            ]
    out = [
        "#### Extraction: regex vs LLM vs hybrid",
        table(["mode", "all five fields right", "message read at all", "latency", "LLM calls", "cost"], head),
        "#### Extraction accuracy by field",
        table(["mode"] + [l for _, l in FIELD_LABELS], fields),
        "#### Extraction by data source",
        table(["mode", "source", "all five fields right"], source),
    ]
    if path:
        out += ["#### Hybrid mode: which path read the message", table(["path", "all five fields right"], path)]
    return out


def category_tables(cat: dict) -> list[str]:
    rows = []
    for stage, label in (("before", "before corrections"), ("after", "after corrections")):
        b = cat[stage]
        rows.append([label, pct(b["accuracy"])] + [count(b["tiers"][t]) for t in ("lookup", "embedding", "llm", "unplaced")])
    note = (
        f"Seeded from {cat['seed_merchants']} merchants in the train split ({cat['train_rows']} rows). "
        f"Corrections simulated: {cat['corrections_made']}, from {cat['correction_rows']} correction rows. "
        f"Scored on {cat['test_rows']} held-out test rows. Embedding tier: {cat['tier2']}. LLM tier: {cat['llm']}."
    )
    return [
        "#### Category accuracy and the tier that resolved each transaction",
        table(["state", "category correct", "resolved by lookup", "by embedding", "by LLM", "unplaced"], rows),
        note,
    ]


def anomaly_tables(an: dict) -> list[str]:
    rows = []
    for key, label in (("per_transaction", "per-transaction rules combined"), ("category_outlier", "category outlier rule"),
                       ("new_merchant_high", "first-time merchant rule"), ("weekly_total", "weekly total rule, counted in weeks")):
        b = an[key]
        rows.append([label, pct(b["precision"]), pct(b["recall"]), f"{b['tp']} / {b['fp']} / {b['fn']}"])
    return [
        "#### Anomaly detection on injected anomalies (synthetic)",
        table(["rule", "precision", "recall", "true positives / false positives / missed"], rows),
        f"{an['injected']} anomalies were injected into {an['history_transactions']} synthetic transactions. "
        f"Flags on the clean history with nothing injected: {pct(an['clean_history_false_alarms'])}. {an['note']}.",
    ]


def render(results: dict) -> str:
    meta = results["meta"]
    llm = meta["llm"]
    by_src = meta["test_rows_by_source"]
    head = (
        f"Test split: {meta['test_rows']} messages ({by_src['synthetic']} synthetic, {by_src['real']} real). "
        f"LLM: {llm['status']}{' (' + llm['model'] + ')' if llm['model'] else ''}. {meta['note']}"
    )
    parts = [head, *extraction_tables(results["extraction"]), *category_tables(results["category"]), *anomaly_tables(results["anomaly"])]
    return "\n\n".join(parts)


def splice(readme: str, block: str) -> str:
    """readme with only the text between the markers replaced. Raises ValueError if the markers are wrong."""
    if readme.count(START) != 1 or readme.count(END) != 1:
        raise ValueError(f"the README must contain {START} and {END} exactly once each")
    a = readme.index(START) + len(START)
    b = readme.index(END)
    if b < a:
        raise ValueError("the end marker comes before the start marker")
    return readme[:a] + "\n\n" + block + "\n\n" + readme[b:]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "results.json")
    ap.add_argument("--readme", type=Path, default=ROOT / "README.md")
    args = ap.parse_args()
    results = json.loads(args.results.read_text(encoding="utf-8"))
    original = args.readme.read_bytes().decode("utf-8")
    try:
        updated = splice(original, render(results))
    except ValueError as e:
        sys.exit(f"render_results: {e}")
    args.readme.write_bytes(updated.encode("utf-8"))
    print(f"updated the results block in {args.readme.name} from {args.results.name}")


if __name__ == "__main__":
    main()
