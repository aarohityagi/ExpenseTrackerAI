import choose_threshold as ct
from tracker.categorize import Categorizer
from tracker.embed import FakeEmbedder
from tracker.normalize import merchant_key
from tracker.schema import LABELED_COLUMNS, write_labeled

SEED = {"Swiggy": "Food", "Zomato": "Food", "Uber": "Transport", "Ola": "Transport"}


def row(i, merchant, category, split):
    r = dict.fromkeys(LABELED_COLUMNS, "")
    return r | {"id": f"r{i}", "merchant": merchant, "category": category, "split": split, "source": "synthetic"}


def test_only_train_rows_of_known_merchants_become_queries(tmp_path):
    f = tmp_path / "l.csv"
    write_labeled(f, [
        row(1, "Swiggy", "Food", "train"), row(2, "Swiggy", "Food", "train"),  # one query, not two
        row(3, "Uber", "Transport", "test"), row(4, "Ola", "Transport", "correction"),
        row(5, "<UPI_PERSON>", "", "train"), row(6, "Unknown Shop", "Food", "train"),
    ])
    assert ct.train_queries(SEED, f) == [("Swiggy", "Food")]


def test_a_merchant_is_never_matched_to_itself():
    emb = FakeEmbedder({"Swiggy": [1, 0], "Zomato": [0.9, 0.1], "Uber": [0, 1], "Ola": [0.1, 0.9]})
    rows = ct.evaluate(Categorizer(SEED, embedder=emb), [("Swiggy", "Food"), ("Uber", "Transport")])
    assert [(r[0], r[2]) for r in rows] == [("Swiggy", "Food"), ("Uber", "Transport")]  # via Zomato and Ola
    assert rows[0][1] < 1.0 and rows[1][1] < 1.0


def table(*pairs):
    return [{"t": t, "accepted": a, "correct": round(a * p), "precision": p if a else None} for t, a, p in pairs]


def test_choose_takes_the_lowest_threshold_that_meets_precision_and_support():
    assert ct.choose(table((0.3, 20, 0.5), (0.4, 12, 0.92), (0.5, 8, 1.0))) == 0.4


def test_choose_skips_a_threshold_with_too_little_support():
    assert ct.choose(table((0.3, 20, 0.5), (0.4, 4, 1.0), (0.5, 6, 1.0))) == 0.5


def test_choose_returns_none_when_nothing_qualifies():
    assert ct.choose(table((0.3, 20, 0.5), (0.4, 3, 1.0), (0.5, 0, 0))) is None


def test_sweep_counts_accepted_and_correct():
    rows = [("a", 0.80, "Food", "Food"), ("b", 0.60, "Food", "Bills"), ("c", 0.31, "Bills", "Bills")]
    by_t = {r["t"]: r for r in ct.sweep(rows)}
    assert (by_t[0.3]["accepted"], by_t[0.3]["correct"]) == (3, 2)
    assert (by_t[0.6]["accepted"], by_t[0.6]["correct"]) == (2, 1)
    assert by_t[0.85]["precision"] is None
