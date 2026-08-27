"""Tests for the katakana -> identifier rewriter.

Two failure modes matter and they pull in opposite directions: missing a term
that should have been rewritten, and rewriting a word that should have been
left alone. Both are covered here, because loosening the matcher to fix the
first is what causes the second.
"""

from __future__ import annotations

import pytest

from speazy.glossary import Glossary
from speazy.kana import kana_key
from speazy.normalize import Normalizer


@pytest.fixture(scope="module")
def norm() -> Normalizer:
    return Normalizer(Glossary.load())


@pytest.mark.parametrize(
    "text,expected",
    [
        ("リアクト", "React"),
        # Long-vowel marks and small kana wobble between engines; folding them
        # away is the point of kana_key.
        ("リアークト", "React"),
        ("ノードモジュールズ", "node_modules"),
        ("ギットハブ", "GitHub"),
        ("パッケージジェイソン", "package.json"),
        ("ポスグレ", "PostgreSQL"),
    ],
)
def test_single_term(norm: Normalizer, text: str, expected: str) -> None:
    assert norm(text) == expected


def test_compound_run_splits_into_two_terms(norm: Normalizer) -> None:
    # One katakana run holding two glossary terms. Greedy longest-match would
    # fuzzy-match the whole run against a single entry; the DP must split it.
    assert norm("ステートフック") == "state hook"


def test_adjacent_terms_do_not_fuse(norm: Normalizer) -> None:
    out = norm("ステートフック")
    assert "statehook" not in out


@pytest.mark.parametrize(
    "text",
    [
        "テストデータをサーバーに送る",
        "エラーメッセージをドキュメントに残す",
        "アプリのパフォーマンスとメモリ使用量",
        "ディレクトリのファイルリストをボタンで表示するページ",
    ],
)
def test_ordinary_loanwords_survive(norm: Normalizer, text: str) -> None:
    """keep_katakana entries must not be eaten by a neighbouring fuzzy match."""
    assert norm(text) == text


def test_user_word_is_not_absorbed_by_interface(norm: Normalizer) -> None:
    # Regression: the matcher used to start mid-word and turn ユーザーインター
    # フェース into "ユ" + interface, because ユーザー folded to a key shorter
    # than the old minimum and never made it into the index.
    assert norm("ユーザーインターフェース") == "ユーザーinterface"


def test_sentence_end_to_end(norm: Normalizer) -> None:
    got = norm("リアクトのステートフックを使ってファイルを読むコンポーネントを書いて")
    assert got == "Reactのstate hookを使ってファイルを読むcomponentを書いて"


def test_non_katakana_is_untouched(norm: Normalizer) -> None:
    text = "このReactのstateを直して、package.jsonも見て"
    assert norm(text) == text


def test_replacements_are_reported(norm: Normalizer) -> None:
    _, reps = norm.apply("リアクトとタイプスクリプト")
    assert [r.term for r in reps] == ["React", "TypeScript"]
    assert all(r.ratio == pytest.approx(1.0) for r in reps)


@pytest.mark.parametrize(
    "a,b",
    [
        ("リアクト", "リアークト"),
        ("キャッシュ", "ｷｬｯｼｭ"),  # halfwidth katakana folds through NFKC
        ("ぱいそん", "パイソン"),  # hiragana folds to katakana
    ],
)
def test_kana_key_collapses_variants(a: str, b: str) -> None:
    assert kana_key(a) == kana_key(b)


def test_kana_key_keeps_voicing() -> None:
    # Voicing distinguishes real terms, so it must survive the fold.
    assert kana_key("バグ") != kana_key("パク")


# --- ascii pass: the engine wrote latin letters, just not our spelling ------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Node Modules を消して", "node_modules を消して"),
        ("package JSON を直して", "package.json を直して"),
        ("TSConfig の設定", "tsconfig.json の設定"),
        ("git ignore に追加", ".gitignore に追加"),
    ],
)
def test_ascii_spelling_is_canonicalised(norm: Normalizer, text: str, expected: str) -> None:
    assert norm(text) == expected


def test_ascii_run_with_a_non_term_keeps_the_rest(norm: Normalizer) -> None:
    # "npm" is a term and already correct; "install" is not a term. Neither the
    # word nor the spacing around it should move.
    assert norm("npm install をやり直して") == "npm install をやり直して"


def test_unknown_ascii_run_is_untouched(norm: Normalizer) -> None:
    assert norm("Stack Trace を見せて") == "Stack Trace を見せて"


def test_already_canonical_ascii_is_untouched(norm: Normalizer) -> None:
    text = "このReactのstateを直して、package.jsonも見て"
    assert norm(text) == text


# --- fragment guard: a term inside a longer katakana word is not a match ----
#
# Found on a real recording: "プラグインのような構成" came out as
# "プRAGインのような構成", because RAG's reading ラグ sits inside プラグイン.
# Slicing a word apart is worse than leaving the katakana alone.


@pytest.mark.parametrize(
    "text",
    [
        "プラグインのような構成がなくてもいい",
        "ラグビーの話",
        "ドラッグアンドドロップ",
        "スクラップ",
        "フラグを立てる",
    ],
)
def test_term_inside_a_longer_word_is_not_extracted(norm: Normalizer, text: str) -> None:
    assert norm(text) == text


def test_short_term_still_matches_when_it_is_the_whole_word(norm: Normalizer) -> None:
    # The guard must not make short entries useless: alone, ラグ really is RAG.
    assert norm("ラグの構成を見直す") == "RAGの構成を見直す"


def test_exact_match_beats_a_longer_fuzzy_one(norm: Normalizer) -> None:
    # コンポーネント (exact) vs コンポーネントツ (fuzzy): the exact match must
    # win, or the ツ of the next word gets eaten.
    assert norm("コンポーネントツリーを見る") == "componentツリーを見る"


# --- filler removal --------------------------------------------------------

from speazy.fillers import FillerFilter  # noqa: E402


@pytest.mark.parametrize(
    "text",
    ["その設定を直して", "あのファイルを開いて", "ちょっと待って", "はい、進めて"],
)
def test_meaningful_words_are_never_stripped(text: str) -> None:
    # These read as fillers to a naive list but carry meaning here, so both
    # levels must leave them alone.
    for level in ("safe", "aggressive"):
        assert FillerFilter(level)(text) == text


def test_safe_level_leaves_ambiguous_words(text: str = "でまあ進めてください") -> None:
    assert FillerFilter("safe")(text) == text


def test_safe_level_strips_unambiguous_fillers() -> None:
    assert FillerFilter("safe")("えっとこれからCMSを作りたい") == "これからCMSを作りたい"


def test_aggressive_level_strips_maa() -> None:
    assert FillerFilter("aggressive")("でまあWordpressほど") == "でWordpressほど"


def test_protected_compound_survives_aggressive() -> None:
    # まあまあ contains まあ but is a word.
    assert FillerFilter("aggressive")("まあまあの出来") == "まあまあの出来"


def test_off_is_a_no_op() -> None:
    text = "えっとまあこれを直して"
    assert FillerFilter("off")(text) == text
