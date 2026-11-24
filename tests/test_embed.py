import sys

import numpy as np
import pytest

from tracker.embed import CharNgramEmbedder, EmbedderUnavailable, FakeEmbedder, SentenceTransformerEmbedder


def test_char_ngram_rows_are_unit_length_and_repeatable():
    e = CharNgramEmbedder()
    a, b = e.embed(["Swiggy", "Zomato"]), e.embed(["Swiggy", "Zomato"])
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0)
    assert np.array_equal(a, b)


def test_char_ngram_measures_spelling_overlap_only():
    e = CharNgramEmbedder()
    same, typo, other = e.embed(["Swiggy Instamart", "Swiggy Instmart", "Netflix"])
    assert same @ same == pytest.approx(1.0)
    assert same @ typo > 0.6 > same @ other


def test_char_ngram_handles_empty_and_short_text():
    out = CharNgramEmbedder().embed(["", "a"])
    assert out.shape == (2, 512) and np.isfinite(out).all()


def test_fake_embedder_normalizes_ignores_case_and_records_calls():
    e = FakeEmbedder({"Foo": [3, 4]})
    out = e.embed(["foo"])
    assert out[0] == pytest.approx([0.6, 0.8])
    assert e.calls == [["foo"]]


def test_fake_embedder_raises_on_an_unknown_text():
    with pytest.raises(KeyError):
        FakeEmbedder({}).embed(["nope"])


def test_missing_library_means_unavailable_not_a_crash(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(EmbedderUnavailable, match="not installed"):
        SentenceTransformerEmbedder()
