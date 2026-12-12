import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from matching import (UnionFind, hash_id, jaccard, mask_email, normalize_text,
                      precision_recall_f1, soundex, string_similarity,
                      wilson_interval)


def test_normalize_text_strips_accents_and_punctuation():
    assert normalize_text("  José   O'Brien-Smith ") == "jose o brien smith"


def test_jaccard_identical_and_disjoint():
    assert jaccard("john smith", "smith john") == 1.0
    assert jaccard("john smith", "mary jones") == 0.0


def test_string_similarity_near_duplicate():
    assert string_similarity("katherine", "catherine") > 0.8
    assert string_similarity("", "abc") == 0.0


def test_soundex_groups_sound_alikes():
    assert soundex("Smith") == soundex("Smyth")
    assert len(soundex("Washington")) == 4


def test_hash_and_mask_do_not_leak():
    assert "john" not in hash_id("john@example.com", "person")
    assert mask_email("john.smith@enron.com") == "j***@enron.com"


def test_precision_recall_f1():
    m = precision_recall_f1([1, 1, 0, 0], [1, 0, 1, 0])
    assert m["tp"] == 1 and m["fp"] == 1 and m["fn"] == 1
    assert abs(m["precision"] - 0.5) < 1e-9
    assert abs(m["f1"] - 0.5) < 1e-9


def test_wilson_interval_bounds():
    lo, hi = wilson_interval(5, 100)
    assert 0 <= lo < 0.05 < hi <= 1


def test_union_find_transitive():
    uf = UnionFind()
    uf.union("a", "b"); uf.union("b", "c")
    assert uf.find("a") == uf.find("c")
