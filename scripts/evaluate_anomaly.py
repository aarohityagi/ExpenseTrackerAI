"""Evaluate anomaly detection on a SYNTHETIC clean history with INJECTED anomalies.

Real ground truth for "unusual spending" does not exist, so the anomalies here are
made up: a seeded generator builds one user's clean debit history, then a known
number of transactions are replaced by inflated copies (3x to 10x the amount, some
at a merchant never seen before). The detector is scored on finding exactly those.
This measures how well the rules catch a big, deliberate spike. It says nothing
about how well they match what a real person would call unusual.

Only transactions that already have min_history earlier transactions in their
category are eligible for injection, so recall excludes the cold-start period,
where the detector flags nothing by design.

Scoring: transaction level for category_outlier and new_merchant_high (precision =
flagged and injected / flagged, recall = flagged and injected / injected); week
level for weekly_total (a week counts as injected when it holds an injected
transaction). The clean history is also run through the detector with nothing
injected, to count false alarms on its own.

  python scripts/evaluate_anomaly.py [--seed 42] [--n 40] [--iforest]
"""
import argparse
import math
import random
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from make_synthetic import MERCHANTS  # noqa: E402
from tracker.anomaly import RULE_NEW_MERCHANT, RULE_OUTLIER, Config, chronological, detect, eligible, week_start, weekly_flags  # noqa: E402
from tracker.schema import Transaction  # noqa: E402

SEED = 42
N_TXNS = 700
N_DAYS = 365
FIRST_DAY = date(2025, 11, 1)
MULT_LOW, MULT_HIGH = 3.0, 10.0
RARE_SHARE = 0.10  # share of transactions at one-off merchants, so first-time merchants occur naturally
FACTOR_BUCKETS = ((3.0, 5.0), (5.0, 8.0), (8.0, 10.0))


def amount_for(rng: random.Random, lo: float, hi: float) -> Decimal:
    median = math.sqrt(lo * hi)
    x = min(max(rng.lognormvariate(math.log(median), 0.35), lo), hi)
    return Decimal(f"{x:.2f}")


def clean_history(seed: int = SEED, n: int = N_TXNS) -> list[Transaction]:
    """One synthetic user: n debits over a year, normal amounts only, sorted by date."""
    rng = random.Random(seed)
    ranges: dict[str, list[tuple[int, int]]] = {}
    for _, _, cat, lo, hi in MERCHANTS:
        ranges.setdefault(cat, []).append((lo, hi))
    rare = [(f"Local Shop {i:02d}", rng.choice(sorted(ranges))) for i in range(60)]
    out = []
    for _ in range(n):
        if rng.random() < RARE_SHARE:
            name, cat = rng.choice(rare)
            lo, hi = rng.choice(ranges[cat])
        else:
            name, _, cat, lo, hi = rng.choice(MERCHANTS)
        out.append(Transaction(
            amount=amount_for(rng, lo, hi), txn_type="debit", date=FIRST_DAY + timedelta(days=rng.randrange(N_DAYS)),
            source_bank="hdfc", merchant=name, category=cat, category_tier=1,
        ))
    return [out[i] for i in sorted(range(n), key=lambda i: (out[i].date, i))]


@dataclass(frozen=True)
class Injected:
    index: int
    kind: str  # "amount" or "new_merchant"
    factor: float


def inject(txns: list[Transaction], seed: int, n: int, min_history: int, new_merchant_share: float = 0.25):
    """Return (history with n anomalies, what was injected). The input is not modified."""
    rng = random.Random(seed * 1000 + 7)
    count: dict[str, int] = {}
    cands = []
    for i, t in enumerate(txns):  # txns are already in date order
        if eligible(t) and count.get(t.category, 0) >= min_history:
            cands.append(i)
        count[t.category] = count.get(t.category, 0) + 1
    picks = sorted(rng.sample(cands, n))
    n_new = round(n * new_merchant_share)
    new_ones = set(rng.sample(picks, n_new))
    out, info = list(txns), []
    for j, i in enumerate(picks):
        factor = round(rng.uniform(MULT_LOW, MULT_HIGH), 2)
        kind = "new_merchant" if i in new_ones else "amount"
        update = {"amount": (txns[i].amount * Decimal(str(factor))).quantize(Decimal("0.01"))}
        if kind == "new_merchant":
            update["merchant"] = f"Injected Vendor {j:02d}"
        out[i] = txns[i].model_copy(update=update)
        info.append(Injected(i, kind, factor))
    return out, info


@dataclass(frozen=True)
class Score:
    tp: int
    fp: int
    fn: int

    @property
    def precision(self) -> float | None:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else None

    @property
    def recall(self) -> float | None:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else None


def score(flagged: set, truth: set) -> Score:
    return Score(len(flagged & truth), len(flagged - truth), len(truth - flagged))


def fmt(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def line(label: str, s: Score) -> str:
    return f"{label:<26} TP={s.tp:<3} FP={s.fp:<3} FN={s.fn:<3} precision={fmt(s.precision)} recall={fmt(s.recall)}"


def run(seed: int, n: int, cfg: Config) -> dict:
    clean = clean_history(seed)
    data, info = inject(clean, seed, n, cfg.min_history)
    truth = {x.index for x in info}
    flags = detect(data, cfg)
    by_rule = {r: {f.index for f in flags if f.rule == r} for r in (RULE_OUTLIER, RULE_NEW_MERCHANT)}
    both = by_rule[RULE_OUTLIER] | by_rule[RULE_NEW_MERCHANT]
    weeks_true = {(data[x.index].category, week_start(data[x.index].date)) for x in info}
    weeks_flag = {(w.category, w.week_start) for w in weekly_flags(data, cfg)}
    clean_flags = detect(clean, cfg)
    return {
        "clean": clean, "data": data, "info": info, "truth": truth, "by_rule": by_rule, "both": both,
        "weeks": score(weeks_flag, weeks_true), "n_weeks_true": len(weeks_true), "n_weeks_flag": len(weeks_flag),
        "clean_flags": clean_flags, "clean_weeks": len(weekly_flags(clean, cfg)),
        "by_kind": {k: score(both, {x.index for x in info if x.kind == k}) for k in ("amount", "new_merchant")},
    }


def iforest(data: list[Transaction], contamination: float, seed: int, min_history: int) -> set[int]:
    """IsolationForest per category on log amount, fit on the whole history (it sees the future)."""
    from sklearn.ensemble import IsolationForest
    import numpy as np

    flagged = set()
    for cat in {t.category for t in data if eligible(t)}:
        idx = [i for i in chronological(data) if eligible(data[i]) and data[i].category == cat]
        if len(idx) <= min_history:
            continue
        x = np.log([[float(data[i].amount)] for i in idx])
        pred = IsolationForest(contamination=contamination, random_state=seed).fit_predict(x)
        flagged |= {i for i, p in zip(idx, pred) if p == -1}
    return flagged


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n", type=int, default=40, help="anomalies to inject")
    ap.add_argument("--spread-seeds", type=int, default=10, help="extra seeds 0..N-1 for a spread (0 to skip)")
    ap.add_argument("--week-factors", type=float, nargs="*", default=[3.0, 5.0, 8.0])
    ap.add_argument("--iforest", action="store_true", help="also score IsolationForest (needs scikit-learn)")
    args = ap.parse_args()
    cfg = Config()

    r = run(args.seed, args.n, cfg)
    n_elig = sum(eligible(t) for t in r["clean"])
    print("SYNTHETIC history with INJECTED anomalies: not real data, no real ground truth.")
    print(f"seed {args.seed}: {len(r['clean'])} debits over {N_DAYS} days, {n_elig} in scope for flagging")
    kinds = {k: sum(x.kind == k for x in r["info"]) for k in ("amount", "new_merchant")}
    print(f"injected {len(r['info'])} anomalies ({kinds['amount']} inflated amount, {kinds['new_merchant']} inflated at a new merchant), "
          f"factor {MULT_LOW:g}x to {MULT_HIGH:g}x")
    print(f"settings: z={cfg.z:g} iqr_k={cfg.iqr_k:g} min_history={cfg.min_history} first_time_pct={cfg.first_time_pct:g} "
          f"week_factor={cfg.week_factor:g} week_window={cfg.week_window} min_weeks={cfg.min_weeks}")
    print()
    print(line("category_outlier", score(r["by_rule"][RULE_OUTLIER], r["truth"])))
    print(line("new_merchant_high", score(r["by_rule"][RULE_NEW_MERCHANT], r["truth"])))
    print(line("per-transaction rules, any", score(r["both"], r["truth"])))
    for k, s in r["by_kind"].items():
        total = s.tp + s.fn
        print(f"  found {s.tp} of {total} '{k}' anomalies (recall {fmt(s.recall)})")
    for lo, hi in FACTOR_BUCKETS:
        ids = {x.index for x in r["info"] if lo <= x.factor < hi or (hi == MULT_HIGH and x.factor == hi)}
        print(f"  found {len(ids & r['both'])} of {len(ids)} injected at {lo:g}x to {hi:g}x")
    print(line(f"weekly_total (weeks)", r["weeks"]) + f"   [{r['n_weeks_true']} weeks hold an injected anomaly, {r['n_weeks_flag']} weeks flagged]")
    nf = len(r["clean_flags"])
    print(f"clean history, nothing injected: {nf} transactions flagged of {n_elig} in scope "
          f"({100 * nf / n_elig:.1f}%), {r['clean_weeks']} weeks flagged")

    if args.week_factors:
        print("\nweekly_total sensitivity to week_factor (a look at the trade-off, NOT used to pick the default):")
        for f in args.week_factors:
            w = run(args.seed, args.n, Config(week_factor=f))
            print(line(f"  week_factor={f:g}", w["weeks"]) + f"   clean history: {w['clean_weeks']} weeks flagged")

    if args.spread_seeds:
        rows = [run(s, args.n, cfg) for s in range(args.spread_seeds)]
        ps = [score(x["both"], x["truth"]) for x in rows]
        pr = [s.precision for s in ps if s.precision is not None]
        rc = [s.recall for s in ps]
        print(f"\nspread over seeds 0..{args.spread_seeds - 1} (per-transaction rules, any): "
              f"precision {min(pr):.3f} to {max(pr):.3f}, recall {min(rc):.3f} to {max(rc):.3f}, "
              f"TP {min(s.tp for s in ps)} to {max(s.tp for s in ps)} of {args.n}")

    if args.iforest:
        try:
            flagged = iforest(r["data"], len(r["truth"]) / n_elig, args.seed, cfg.min_history)
        except ImportError:
            print("\nIsolationForest: not run (scikit-learn is not installed)")
        else:
            print("\nIsolationForest, per category on log amount, contamination = true injected share "
                  "(it is told the answer's size, and sees future rows, so this is an optimistic comparison):")
            print(line("isolation_forest", score(flagged, r["truth"])))


if __name__ == "__main__":
    main()
