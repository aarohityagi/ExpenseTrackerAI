"""Choose the Tier 2 similarity threshold on the TRAIN split only.

Method, fixed before the first run:
  queries   every distinct merchant label in the train split that is in the table
            (masked people and unlabeled rows are skipped). One query per merchant.
  protocol  leave one merchant out: each query is matched against the table WITHOUT
            itself, which is the situation Tier 2 exists for (a merchant the table
            does not have). The nearest remaining merchant's category is the guess.
  grid      0.30 to 0.95 in steps of 0.05.
  rule      the lowest grid value whose precision is at least 0.90 with at least 5
            accepted queries. If no value qualifies, the threshold is null and
            Tier 2 stays off for that embedder.
Correction and test rows are never read. The entry is written to
data/tier2_threshold.json under the embedder's name.

  python scripts/choose_threshold.py --embedder minilm     # the real model
  python scripts/choose_threshold.py --embedder standin    # character trigrams, a stand-in
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tracker.categorize import THRESHOLD_FILE, Categorizer, load_embedder, load_seed  # noqa: E402
from tracker.embed import CharNgramEmbedder  # noqa: E402
from tracker.normalize import merchant_key  # noqa: E402
from tracker.schema import read_labeled  # noqa: E402

GRID = [round(0.30 + 0.05 * i, 2) for i in range(14)]
MIN_PRECISION = 0.90
MIN_ACCEPTED = 5


def train_queries(seed: dict[str, str], labeled: Path) -> list[tuple[str, str]]:
    """(merchant, category label) per distinct train merchant that is in the table."""
    names = {merchant_key(n): n for n in seed}
    out = {}
    for r in read_labeled(labeled):
        if r["split"] == "train" and (key := merchant_key(r["merchant"])) in names:
            out[key] = (names[key], r["category"])
    return sorted(out.values())


def evaluate(cat: Categorizer, queries: list[tuple[str, str]]) -> list[tuple[str, float, str, str]]:
    """(merchant, similarity, guessed category, true category) with the merchant left out."""
    rows = []
    for name, truth in queries:
        hit = cat.nearest(name, exclude=frozenset({merchant_key(name)}))
        if hit:
            rows.append((name, hit[2], hit[1], truth))
    return rows


def sweep(rows: list[tuple[str, float, str, str]]) -> list[dict]:
    out = []
    for t in GRID:
        acc = [r for r in rows if r[1] >= t]
        ok = sum(r[2] == r[3] for r in acc)
        out.append({"t": t, "accepted": len(acc), "correct": ok, "precision": ok / len(acc) if acc else None})
    return out


def choose(table: list[dict]) -> float | None:
    for row in table:
        if row["accepted"] >= MIN_ACCEPTED and row["precision"] >= MIN_PRECISION:
            return row["t"]
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--embedder", choices=("minilm", "standin"), required=True)
    ap.add_argument("--file", type=Path, default=ROOT / "data" / "labeled" / "synthetic.csv")
    ap.add_argument("--out", type=Path, default=THRESHOLD_FILE)
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    if args.embedder == "minilm":
        emb, why = load_embedder()
        if emb is None:
            print(f"not run: {why}")
            sys.exit(2)
    else:
        emb = CharNgramEmbedder()
        print("STAND-IN embedder: character trigrams, measures spelling overlap, not meaning")

    seed = load_seed()
    queries = train_queries(seed, args.file)
    rows = evaluate(Categorizer(seed, embedder=emb), queries)
    table = sweep(rows)
    baseline_cat, baseline_n = Counter(seed.values()).most_common(1)[0]
    baseline = sum(truth == baseline_cat for _, truth in queries) / len(queries)

    print(f"embedder: {emb.name}  file: {args.file.name}  split: train")
    print(f"table merchants: {len(seed)}  train merchants queried: {len(queries)}  nearest found: {len(rows)}")
    print(f"always guessing the most common table category ({baseline_cat}) is right for {baseline:.2f} of queries")
    print("threshold  accepted  correct  precision")
    for r in table:
        p = "-" if r["precision"] is None else f"{r['precision']:.2f}"
        print(f"{r['t']:>9.2f}  {r['accepted']:>8}  {r['correct']:>7}  {p:>9}")
    chosen = choose(table)
    print(f"rule: lowest threshold with precision >= {MIN_PRECISION} and >= {MIN_ACCEPTED} accepted")
    print("chosen threshold: " + (f"{chosen}" if chosen is not None else "none (no value qualifies, Tier 2 stays off)"))

    if not args.no_write:
        try:
            data = json.loads(args.out.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        data[emb.name] = {
            "threshold": chosen, "chosen_on": "train", "queries": len(queries),
            "min_precision": MIN_PRECISION, "min_accepted": MIN_ACCEPTED, "grid": table,
        }
        args.out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
