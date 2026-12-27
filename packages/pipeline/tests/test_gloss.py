"""Tests for rule-based English -> ISL SOV glossing, lemmatization, NMM tags, and timing."""

from __future__ import annotations

import pytest

from isl_caption.gloss import gloss_cue, gloss_text, lemmatize_word


def test_lemmatize_irregular_and_suffix_rules() -> None:
    assert lemmatize_word("going") == "GO"
    assert lemmatize_word("walking") == "WALK"
    assert lemmatize_word("worked") == "WORK"
    assert lemmatize_word("books") == "BOOK"
    assert lemmatize_word("running") == "RUN"
    assert lemmatize_word("making") == "MAKE"
    assert lemmatize_word("stopped") == "STOP"
    assert lemmatize_word("studies") == "STUDY"
    assert lemmatize_word("children") == "CHILD"
    assert lemmatize_word("morning") == "MORNING"
    assert lemmatize_word("always") == "ALWAYS"
    assert lemmatize_word("today") == "TODAY"


def test_time_fronting_and_sov_reordering() -> None:
    res = gloss_text("I am going to school tomorrow.")
    glosses = [t.gloss for t in res.tokens]
    assert glosses == ["TOMORROW", "I", "SCHOOL", "GO"]
    assert res.tokens[0].token_type == "time"
    assert res.tokens[0].nmm == "topic"
    assert "topic" in res.nmm_markers


def test_wh_question_right_periphery_and_nmm() -> None:
    res_name = gloss_text("What is your name?")
    assert [t.gloss for t in res_name.tokens] == ["YOUR", "NAME", "WHAT"]
    assert res_name.tokens[-1].token_type == "wh"
    assert "wh_question" in res_name.nmm_markers

    res_where = gloss_text("Where are you going?")
    assert [t.gloss for t in res_where.tokens] == ["YOU", "GO", "WHERE"]
    assert "wh_question" in res_where.nmm_markers


def test_yn_question_strips_auxiliary_and_sets_nmm() -> None:
    res = gloss_text("Do you understand ISL?")
    assert [t.gloss for t in res.tokens] == ["YOU", "ISL", "UNDERSTAND"]
    assert "yn_question" in res.nmm_markers
    assert all(t.nmm == "yn_question" for t in res.tokens)


def test_negation_right_periphery_and_contractions() -> None:
    res = gloss_text("I don't eat meat.")
    assert [t.gloss for t in res.tokens] == ["I", "MEAT", "EAT", "NOT"]
    assert res.tokens[-1].token_type == "neg"
    assert "negation" in res.nmm_markers

    res_future_neg = gloss_text("I am not going to school tomorrow.")
    assert [t.gloss for t in res_future_neg.tokens] == ["TOMORROW", "I", "SCHOOL", "GO", "NOT"]
    assert "topic" in res_future_neg.nmm_markers
    assert "negation" in res_future_neg.nmm_markers


def test_topic_fronting_and_article_stripping() -> None:
    res = gloss_text("The book, I like it.")
    assert [t.gloss for t in res.tokens] == ["BOOK", "I", "IT", "LIKE"]
    assert res.tokens[0].token_type == "topic"
    assert res.tokens[0].nmm == "topic"
    assert "topic" in res.nmm_markers


def test_token_timings_fit_strictly_inside_cue_window() -> None:
    res = gloss_cue("Yesterday I bought a book.", start_sec=1.5, end_sec=4.2)
    assert [t.gloss for t in res.tokens] == ["YESTERDAY", "I", "BOOK", "BUY"]
    assert res.tokens[0].start_sec == pytest.approx(1.5)
    assert res.tokens[-1].end_sec == pytest.approx(4.2)
    for prev, curr in zip(res.tokens, res.tokens[1:]):
        assert prev.start_sec < prev.end_sec
        assert prev.end_sec == pytest.approx(curr.start_sec, abs=1e-3)
