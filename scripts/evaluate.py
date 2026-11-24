"""Evaluate the extractor, categorizer and anomaly rules. Reports on the TEST split only.

Writes results/results.json and results/failures.csv. render_results.py turns the
json into the table in the README. Nothing here is typed by hand.

Every figure is a cell {correct, n, value, status}. n is the sample size. A slice
with no rows says "n=0, not measured" and is never left out. Things that need the
LLM say "not run (LLM not configured)" when LLM_BASE_URL or LLM_MODEL is unset.

Extraction (per message; a message no path could read counts as wrong in every field):
  regex_only  the regex parsers only
  llm_only    every message goes to the LLM, no regex
  hybrid      regex first, the LLM only for messages the parsers did not handle
Field accuracy is exact: amount, date, type, UPI reference, and the merchant after
normalization (case-insensitive). "overall" needs all five right.
Latency is measured per message with a wall clock. LLM latency counts only live
calls; replies read from the disk cache have no latency, and a mode with cached
replies says so instead of reporting a number. Cost is computed only when
LLM_PRICE_IN_PER_M and LLM_PRICE_OUT_PER_M (dollars per million tokens) are both set
and the endpoint reported token counts.

Categories: the lookup is seeded from the TRAIN split only. "Before" scores the test
split with that seed. The correction split then simulates a user: each correction row
whose category comes out wrong is corrected. "After" scores the same test split again.
The input is the labeled merchant name, so this isolates the categorizer from parsing.
A masked person is expected to be Transfers. Tier 2 runs only if the embedding model
loads and has a chosen threshold; otherwise it says why it did not run.

Anomalies: scripts/evaluate_anomaly.py on a separate SYNTHETIC history with injected
spikes (seed 42), not on the test split.

Both data files are synthetic unless a gitignored data/labeled/real*.csv exists, in
which case its test rows are reported as source "real". Failures from real rows go to
results/failures_real.csv (gitignored), never to failures.csv.
"""
import argparse
import csv
import json
import os
import statistics
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evaluate_anomaly import SEED as ANOMALY_SEED  # noqa: E402
from evaluate_anomaly import run as run_anomaly  # noqa: E402
from evaluate_anomaly import score as anomaly_score  # noqa: E402
from tracker.anomaly import RULE_NEW_MERCHANT, RULE_OUTLIER, Config  # noqa: E402
from tracker.categorize import Categorizer, load_embedder, load_threshold  # noqa: E402
from tracker.llm_fallback import HttpxClient, LLMFallback, config_from_env  # noqa: E402
from tracker.masking import PERSON_TOKEN, mask  # noqa: E402
from tracker.parsers import parse_message  # noqa: E402
from tracker.schema import CATEGORIES, Transaction, read_labeled  # noqa: E402

FIELDS = ("amount", "date", "merchant", "txn_type", "upi_ref")
SOURCES = ("synthetic", "real")
NOT_CONFIGURED = "not run (LLM not configured)"


def cell(correct: int, n: int) -> dict:
    return {"correct": correct, "n": n, "value": correct / n if n else None, "status": "measured" if n else "n=0, not measured"}


# extraction

@dataclass
class Outcome:
    row: dict
    path: str  # regex | llm | none
    txn: Transaction | None
    reason: str
    seconds: float


def field_errors(row: dict, txn: Transaction | None) -> dict[str, tuple[str, str]]:
    """{field: (expected, got)} for every wrong field. A missing transaction is wrong everywhere."""
    expected = {
        "amount": f"{Decimal(row['amount']):.2f}", "date": row["date"], "merchant": row["merchant"],
        "txn_type": row["txn_type"], "upi_ref": row["upi_ref"],
    }
    if txn is None:
        return {f: (expected[f], "") for f in FIELDS}
    got = {
        "amount": f"{txn.amount:.2f}", "date": txn.date.isoformat(), "merchant": txn.merchant or "",
        "txn_type": txn.txn_type, "upi_ref": txn.upi_ref or "",
    }
    same = lambda f: expected[f].lower() == got[f].lower() if f == "merchant" else expected[f] == got[f]  # noqa: E731
    return {f: (expected[f], got[f]) for f in FIELDS if not same(f)}


def run_regex(rows: list[dict]) -> list[Outcome]:
    out = []
    for r in rows:
        t0 = time.perf_counter()
        txn, _ = parse_message(r["message"])
        out.append(Outcome(r, "regex" if txn else "none", txn, "ok" if txn else "no parser matched", time.perf_counter() - t0))
    return out


def run_llm(rows: list[dict], fb: LLMFallback) -> list[Outcome]:
    out = []
    for r in rows:
        t0 = time.perf_counter()
        res = fb.extract(r["message"])
        out.append(Outcome(r, "llm" if res.txn else "none", res.txn, res.reason, time.perf_counter() - t0))
    return out


def run_hybrid(rows: list[dict], regex: list[Outcome], fb: LLMFallback) -> list[Outcome]:
    out = []
    for r, first in zip(rows, regex):
        if first.txn is not None:
            out.append(first)
            continue
        t0 = time.perf_counter()
        res = fb.extract(r["message"])
        out.append(Outcome(r, "llm" if res.txn else "none", res.txn, res.reason, first.seconds + time.perf_counter() - t0))
    return out


def score_slice(outcomes: list[Outcome]) -> dict:
    n = len(outcomes)
    errs = [field_errors(o.row, o.txn) for o in outcomes]
    block = {f: cell(sum(f not in e for e in errs), n) for f in FIELDS}
    block["overall"] = cell(sum(not e for e in errs), n)
    block["handled"] = cell(sum(o.txn is not None for o in outcomes), n)
    return block


def latency(outcomes: list[Outcome]) -> dict:
    ms = [o.seconds * 1000 for o in outcomes]
    if not ms:
        return {"status": "n=0, not measured", "n": 0}
    return {"status": "measured", "n": len(ms), "mean_ms": statistics.fmean(ms), "median_ms": statistics.median(ms), "max_ms": max(ms)}


def llm_usage(fb: LLMFallback, n_messages: int, prices: tuple[float | None, float | None]) -> dict:
    s = fb.summary()
    live, cached = s["endpoint_calls"], s["cache_hits"]
    usage = {
        "messages": n_messages, "endpoint_calls": live, "cache_hits": cached, "prompt_tokens": s["prompt_tokens"],
        "completion_tokens": s["completion_tokens"], "mean_call_latency_s": s["mean_latency_s"],
    }
    if live == 0:
        usage["latency"] = {"status": "not measured (no live endpoint calls)" if n_messages else "n=0, not measured", "n": 0}
    else:
        usage["latency"] = {"status": "measured", "n": live, "mean_s": s["mean_latency_s"]}
    pin, pout = prices
    if pin is None or pout is None:
        usage["cost"] = {"status": "not measured (LLM_PRICE_IN_PER_M and LLM_PRICE_OUT_PER_M not set)", "n": n_messages}
    elif cached or s["calls_without_token_counts"] or live == 0:
        usage["cost"] = {"status": "not measured (some replies were cached or the endpoint reported no token counts)", "n": n_messages}
    else:
        usd = s["prompt_tokens"] * pin / 1e6 + s["completion_tokens"] * pout / 1e6
        usage["cost"] = {"status": "measured", "n": n_messages, "usd": usd, "usd_per_1000_messages": usd / n_messages * 1000}
    return usage


def by_source(outcomes: list[Outcome]) -> dict:
    return {s: score_slice([o for o in outcomes if o.row["source"] == s]) for s in SOURCES}


def sub_cache(cache_dir: Path | None, name: str) -> Path | None:
    """Each mode gets its own reply cache, so one mode's cached replies cannot hide another's latency and cost."""
    return cache_dir / name if cache_dir is not None else None


def extraction(rows: list[dict], fb: LLMFallback, prices) -> tuple[dict, dict[str, list[Outcome]]]:
    regex = run_regex(rows)
    modes = {
        "regex_only": {
            "status": "measured", "overall": score_slice(regex), "by_source": by_source(regex), "latency": latency(regex),
            "cost": {"status": "measured", "n": len(rows), "usd": 0.0, "note": "no API calls"},
        }
    }
    all_outcomes = {"regex_only": regex}
    if not fb.enabled:
        modes["llm_only"] = {"status": NOT_CONFIGURED, "reason": fb.disabled_reason}
        modes["hybrid"] = {"status": NOT_CONFIGURED, "reason": fb.disabled_reason}
        return modes, all_outcomes
    only_fb = LLMFallback(fb.client, fb.model, sub_cache(fb.cache_dir, "eval_llm_only"), fb.disabled_reason, fb.clock)
    llm_only = run_llm(rows, only_fb)
    all_outcomes["llm_only"] = llm_only
    modes["llm_only"] = {
        "status": "measured", "overall": score_slice(llm_only), "by_source": by_source(llm_only),
        "usage": llm_usage(only_fb, len(rows), prices),
    }
    hybrid_fb = LLMFallback(fb.client, fb.model, sub_cache(fb.cache_dir, "eval_hybrid"), fb.disabled_reason, fb.clock)
    hybrid = run_hybrid(rows, regex, hybrid_fb)
    all_outcomes["hybrid"] = hybrid
    modes["hybrid"] = {
        "status": "measured", "overall": score_slice(hybrid), "by_source": by_source(hybrid),
        "by_path": {p: score_slice([o for o in hybrid if o.path == p]) for p in ("regex", "llm")}
        | {"unhandled": {"n": sum(o.path == "none" for o in hybrid)}},
        "latency": latency(hybrid), "usage": llm_usage(hybrid_fb, len(rows), prices),
    }
    if modes["hybrid"]["usage"]["cache_hits"]:
        modes["hybrid"]["latency"] = {"status": "not measured (some LLM replies came from the cache)", "n": len(rows)}
    return modes, all_outcomes


# categories

def expected_category(row: dict) -> str:
    if row["merchant"] == PERSON_TOKEN:
        return "Transfers"
    return row["category"] or "Uncategorized"


def seed_from(rows: list[dict]) -> dict[str, str]:
    return {r["merchant"]: r["category"] for r in rows if r["merchant"] and r["merchant"] != PERSON_TOKEN and r["category"] in CATEGORIES}


def score_categories(cat: Categorizer, rows: list[dict]) -> tuple[dict, list[dict]]:
    tiers: Counter[str] = Counter()
    ok_by_tier: Counter[str] = Counter()
    correct, wrong = 0, []
    for r in rows:
        res = cat.categorize(r["merchant"])
        want = expected_category(r)
        key = str(res.tier) if res.tier else "none"
        tiers[key] += 1
        if res.category == want:
            correct += 1
            ok_by_tier[key] += 1
        else:
            wrong.append({"row": r, "expected": want, "got": res.category, "tier": key, "why": res.reason})
    n = len(rows)
    names = {"1": "lookup", "2": "embedding", "3": "llm", "none": "unplaced"}
    block = {
        "accuracy": cell(correct, n),
        "tiers": {names[k]: cell(tiers[k], n) for k in names},
        "accuracy_by_tier": {names[k]: cell(ok_by_tier[k], tiers[k]) for k in names},
    }
    return block, wrong


def categories(train, correction, test, make: Callable[[dict[str, str]], Categorizer]) -> tuple[dict, list[dict], list[dict]]:
    cat = make(seed_from(train))
    before, wrong_before = score_categories(cat, test)
    made = 0
    for r in correction:
        want = expected_category(r)
        if cat.categorize(r["merchant"]).category != want and cat.correct(r["merchant"], want):
            made += 1
    after, wrong_after = score_categories(cat, test)
    return {
        "seed_merchants": len(seed_from(train)), "train_rows": len(train), "correction_rows": len(correction),
        "corrections_made": made, "test_rows": len(test), "tier2": cat.tier2_status,
        "llm": "on" if cat.llm else "off", "before": before, "after": after,
    }, wrong_before, wrong_after


def default_categorizer(seed: dict[str, str]) -> Categorizer:
    embedder, status = load_embedder()
    threshold = None
    if embedder is not None:
        threshold, status = load_threshold(embedder.name)
    config, _ = config_from_env(os.environ)
    llm = None
    if config is not None:
        try:
            llm = HttpxClient(config)
        except ImportError:
            pass
    return Categorizer(seed, embedder=embedder, threshold=threshold, llm=llm, embedder_status=status)


# anomalies

def anomalies(n_inject: int = 40) -> dict:
    r = run_anomaly(ANOMALY_SEED, n_inject, Config())

    def block(flagged: set) -> dict:
        s = anomaly_score(flagged, r["truth"])
        return {"tp": s.tp, "fp": s.fp, "fn": s.fn, "precision": cell(s.tp, s.tp + s.fp), "recall": cell(s.tp, s.tp + s.fn)}

    w = r["weeks"]
    return {
        "note": "synthetic history with injected spikes (3x to 10x), seed %d; not the test split" % ANOMALY_SEED,
        "history_transactions": len(r["clean"]), "injected": len(r["info"]),
        "per_transaction": block(r["both"]), "category_outlier": block(r["by_rule"][RULE_OUTLIER]),
        "new_merchant_high": block(r["by_rule"][RULE_NEW_MERCHANT]),
        "weekly_total": {"tp": w.tp, "fp": w.fp, "fn": w.fn, "precision": cell(w.tp, w.tp + w.fp), "recall": cell(w.tp, w.tp + w.fn)},
        "clean_history_false_alarms": cell(len(r["clean_flags"]), len(r["clean"])),
    }


# failures

FAIL_COLUMNS = ["kind", "mode", "id", "source", "message", "fields", "expected", "got"]


def extraction_failures(mode: str, outcomes: list[Outcome]) -> list[dict]:
    out = []
    for o in outcomes:
        errs = field_errors(o.row, o.txn)
        if errs:
            out.append({
                "kind": "extraction", "mode": mode, "id": o.row["id"], "source": o.row["source"],
                "message": mask(o.row["message"]), "fields": ",".join(errs),
                "expected": "; ".join(f"{k}={v[0]}" for k, v in errs.items()),
                "got": "(no transaction: %s)" % o.reason if o.txn is None else "; ".join(f"{k}={v[1]}" for k, v in errs.items()),
            })
    return out


def category_failures(mode: str, wrong: list[dict]) -> list[dict]:
    return [
        {
            "kind": "category", "mode": mode, "id": w["row"]["id"], "source": w["row"]["source"],
            "message": mask(w["row"]["message"]), "fields": "category", "expected": f"category={w['expected']}",
            "got": f"category={w['got']} (tier {w['tier']}: {w['why']})",
        }
        for w in wrong
    ]


def write_failures(rows: list[dict], out: Path, real_out: Path) -> None:
    for path, keep in ((out, lambda r: r["source"] != "real"), (real_out, lambda r: r["source"] == "real")):
        sel = [r for r in rows if keep(r)]
        if path == real_out and not sel:
            path.unlink(missing_ok=True)
            continue
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, FAIL_COLUMNS, lineterminator="\n")
            w.writeheader()
            w.writerows(sel)


# main

def load_rows(files: list[Path]) -> list[dict]:
    return [r for f in files for r in read_labeled(f) if r["amount"]]


def evaluate(files: list[Path], fb: LLMFallback, make_categorizer, prices) -> tuple[dict, list[dict]]:
    rows = load_rows(files)
    split = lambda s: [r for r in rows if r["split"] == s]  # noqa: E731
    test = split("test")
    modes, outcomes = extraction(test, fb, prices)
    cats, wrong_before, wrong_after = categories(split("train"), split("correction"), test, make_categorizer)
    failures = [f for name, outs in outcomes.items() for f in extraction_failures(name, outs)]
    failures += category_failures("category_before", wrong_before) + category_failures("category_after", wrong_after)
    results = {
        "meta": {
            "split": "test", "files": [f.name for f in files], "test_rows": len(test),
            "test_rows_by_source": {s: sum(r["source"] == s for r in test) for s in SOURCES},
            "llm": {"configured": fb.enabled, "model": fb.model or None, "status": "configured" if fb.enabled else fb.disabled_reason},
            "note": "Rows are synthetic unless the source says real. Accuracy on synthetic data is optimistic: the parsers and the generator share assumptions.",
        },
        "extraction": modes, "category": cats, "anomaly": anomalies(),
    }
    return results, failures



def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--file", type=Path, default=ROOT / "data" / "labeled" / "synthetic.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    files = [args.file, *sorted((ROOT / "data" / "labeled").glob("real*.csv"))]
    prices = tuple(float(v) if (v := os.environ.get(k)) else None for k in ("LLM_PRICE_IN_PER_M", "LLM_PRICE_OUT_PER_M"))
    results, failures = evaluate(files, LLMFallback.from_env(), default_categorizer, prices)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_failures(failures, args.out / "failures.csv", args.out / "failures_real.csv")
    print(f"test rows: {results['meta']['test_rows']}  failures written: {len(failures)}")
    print(f"wrote {args.out / 'results.json'} and {args.out / 'failures.csv'}")


if __name__ == "__main__":
    main()
