"""Tests for subtitle parsing (.srt, .vtt) and multilingual plain-text segmentation."""

from __future__ import annotations

import pytest

from isl_caption.subtitles import detect_format, parse_srt, parse_subtitles, parse_timestamp, parse_vtt, segment_plain_text


def test_detect_format_all_types() -> None:
    vtt = "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nHello world\n"
    srt = "1\n00:00:01,000 --> 00:00:03,000\nHello world\n"
    plain = "Hello world. Tomorrow I am going to school."
    assert detect_format(vtt) == "vtt"
    assert detect_format("\ufeffWEBVTT - Demo\n\n00:01.000 --> 00:02.500\nHi\n") == "vtt"
    assert detect_format(srt) == "srt"
    assert detect_format(plain) == "text"
    assert detect_format("") == "text"


def test_parse_timestamp_formats() -> None:
    assert parse_timestamp("00:00:01,500") == pytest.approx(1.5)
    assert parse_timestamp("01:02:03.250") == pytest.approx(3723.25)
    assert parse_timestamp("02:10.05") == pytest.approx(130.05)
    with pytest.raises(ValueError):
        parse_timestamp("00:75:00.000")


def test_parse_srt_multiline_tags_and_bom() -> None:
    srt = (
        "\ufeff1\r\n"
        "00:00:00,500 --> 00:00:02,750\r\n"
        "<i>Hello</i>\r\n"
        "{\\an8}Thank you &amp; welcome!\r\n"
        "\r\n"
        "2\r\n"
        "00:00:03,000 --> 00:00:05,200\r\n"
        "What is your name?\r\n"
    )
    cues = parse_srt(srt)
    assert len(cues) == 2
    assert cues[0].index == 1
    assert cues[0].start_sec == pytest.approx(0.5)
    assert cues[0].end_sec == pytest.approx(2.75)
    assert cues[0].text == "Hello Thank you & welcome!"
    assert cues[1].index == 2
    assert cues[1].text == "What is your name?"


def test_parse_srt_inverted_timestamps_raise() -> None:
    bad = "1\n00:00:05,000 --> 00:00:02,000\nOops\n"
    with pytest.raises(ValueError, match="precedes"):
        parse_srt(bad)


def test_parse_vtt_headers_notes_styles_and_settings() -> None:
    vtt = (
        "WEBVTT Kind: captions; Language: hi\n"
        "\n"
        "NOTE This is a multi-line\n"
        "comment block that should be skipped.\n"
        "\n"
        "STYLE\n"
        "::cue { color: yellow; }\n"
        "\n"
        "intro\n"
        "00:00.500 --> 00:02,250 align:start position:10% line:80%\n"
        "<v Speaker>नमस्ते!</v>\n"
        "\n"
        "00:00:02.500 --> 00:00:05.000\n"
        "<c.highlight>Tomorrow I am going</c> to school.\n"
    )
    cues = parse_vtt(vtt)
    assert len(cues) == 2
    assert cues[0].start_sec == pytest.approx(0.5)
    assert cues[0].end_sec == pytest.approx(2.25)
    assert cues[0].text == "नमस्ते!"
    assert cues[1].start_sec == pytest.approx(2.5)
    assert cues[1].end_sec == pytest.approx(5.0)
    assert cues[1].text == "Tomorrow I am going to school."


def test_segment_plain_text_english_and_devanagari_danda() -> None:
    hindi = "नमस्ते। आपका नाम क्या है? कल मैं स्कूल जाऊँगा॥ धन्यवाद।"
    cues = segment_plain_text(hindi, wpm=120, pause_sec=0.2, min_cue_sec=1.0)
    assert len(cues) == 4
    assert cues[0].text == "नमस्ते।"
    assert cues[1].text == "आपका नाम क्या है?"
    assert cues[2].text == "कल मैं स्कूल जाऊँगा॥"
    assert cues[3].text == "धन्यवाद।"
    for prev, curr in zip(cues, cues[1:]):
        assert curr.start_sec >= prev.end_sec


def test_segment_plain_text_preserves_abbreviations_and_decimals() -> None:
    text = "Dr. Sharma scored 98.5 today. He is happy!"
    cues = segment_plain_text(text, wpm=130)
    assert len(cues) == 2
    assert cues[0].text == "Dr. Sharma scored 98.5 today."
    assert cues[1].text == "He is happy!"


def test_parse_subtitles_auto_dispatch() -> None:
    fmt, cues = parse_subtitles("WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nHello.\n", fmt="auto")
    assert fmt == "vtt"
    assert len(cues) == 1
    with pytest.raises(ValueError, match="Unsupported subtitle format"):
        parse_subtitles("hi", fmt="ass")


@pytest.mark.parametrize("separator", ["\n \t\n", "\r\n  \r\n\t\r\n"])
@pytest.mark.parametrize("fmt", ["srt", "vtt"])
def test_timed_subtitle_whitespace_only_separators(fmt: str, separator: str) -> None:
    if fmt == "srt":
        fixture = (
            "1\n00:00:01,000 --> 00:00:03,000\nA triangle has\n   three sides."
            + separator
            + "2\n00:00:04,000 --> 00:00:07,000\nA square has four equal sides."
        )
    else:
        fixture = (
            "WEBVTT" + separator + "NOTE Synthetic lesson metadata" + separator
            + "00:01.000 --> 00:03.000\nA triangle has\n   three sides."
            + separator
            + "00:04.000 --> 00:07.000\nA square has four equal sides."
        )
    resolved, cues = parse_subtitles(fixture, fmt=fmt)
    assert resolved == fmt
    assert [(cue.index, cue.start_sec, cue.end_sec, cue.text) for cue in cues] == [
        (1, 1.0, 3.0, "A triangle has three sides."),
        (2, 4.0, 7.0, "A square has four equal sides."),
    ]
