"""Tests for the in-house vocabulary layer.

The dangerous direction here is a repair that fires inside an unrelated word --
the mistake the old katakana matcher made. These tests pin that down.
"""

from __future__ import annotations

import pytest

from speazy.vocabulary import Term, Vocabulary


@pytest.fixture
def vocab() -> Vocabulary:
    return Vocabulary(
        terms=[
            Term(text="後確", yomi="あとかく", fix=["あと核", "あと格", "あと覚"]),
            Term(text="名寄せ", yomi="なよせ"),
        ]
    )


def test_hint_uses_the_parenthesised_reading(vocab: Vocabulary) -> None:
    # Measured: this form recovered 後確 where a bare word list did not.
    assert vocab.hint() == "Vocabulary: 後確(あとかく), 名寄せ(なよせ)"


def test_term_without_reading_is_offered_bare() -> None:
    assert Vocabulary(terms=[Term(text="突合")]).hint() == "Vocabulary: 突合"


def test_empty_vocabulary_produces_no_hint() -> None:
    assert Vocabulary().hint() == ""


def test_repair_replaces_an_observed_misrecognition(vocab: Vocabulary) -> None:
    out, reps = vocab.repair("バッチを回した後、あと核をお願いします。")
    assert out == "バッチを回した後、後確をお願いします。"
    assert reps == [("あと核", "後確")]


def test_repair_leaves_unrelated_text_alone(vocab: Vocabulary) -> None:
    text = "ご確認をお願いします。"
    assert vocab.repair(text) == (text, [])


def test_repair_prefers_the_longest_match() -> None:
    # A short wrong form that is a prefix of a longer one must not win.
    v = Vocabulary(terms=[Term(text="後確", fix=["あと核", "あと核心"])])
    out, _ = v.repair("あと核心を見る")
    assert out == "後確を見る"


def test_risky_fixes_flags_kana_only_entries() -> None:
    # A kana-only left side is probably a real reading of something else.
    v = Vocabulary(terms=[Term(text="後確", fix=["あとかく"])])
    assert ("あとかく", "後確") in v.risky_fixes()


def test_risky_fixes_flags_very_short_entries() -> None:
    v = Vocabulary(terms=[Term(text="代替え", fix=["大外"])])
    assert ("大外", "代替え") in v.risky_fixes()


def test_round_trip_through_yaml(tmp_path, vocab: Vocabulary) -> None:
    path = tmp_path / "v.yaml"
    vocab.save(path)
    again = Vocabulary.load(path)
    assert [t.text for t in again.terms] == ["後確", "名寄せ"]
    assert again.terms[0].fix == ["あと核", "あと格", "あと覚"]
    assert again.hint() == vocab.hint()


def test_missing_file_is_an_empty_vocabulary(tmp_path) -> None:
    assert Vocabulary.load(tmp_path / "nope.yaml").terms == []
