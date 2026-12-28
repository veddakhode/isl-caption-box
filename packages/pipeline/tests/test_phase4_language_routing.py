"""Conservative language routing: safety of availability, not linguistic accuracy."""
from __future__ import annotations

import pytest

from isl_caption import translate
from isl_caption.translate import normalize_language_tag, translate_texts


@pytest.mark.parametrize('text', ['kal main ghar nahi jaunga', 'aaj exam kitne baje hai?',
                                 'mujhe paani chahiye', 'kya tumne do ticket liye?',
                                 'main kal nahi aa sakta'])
def test_roman_hindi_never_false_english_identity(text: str) -> None:
    result = translate_texts([text], prefer_neural=False)
    assert result.translations == [text]
    assert result.source_language == 'hin_Deva'
    assert result.cue_language_routes[0].raw_label == 'hin_Latn'
    assert result.cue_language_routes[0].status == 'romanized_text_only'
    assert not result.can_gloss(0)
    assert result.cue_translation_backends == ['passthrough_demo']
    assert any('transliteration' in w for w in result.warnings)


@pytest.mark.parametrize('text', ['Kal meeting hai, please time pe aana.', 'आज class online नहीं है।',
                                 'Please अपना phone बंद करो।', 'I need help, mujhe rasta nahi pata.',
                                 'मी उद्या office ला जाणार नाही.', '123 / 15:30', '...', '🙏',
                                 'OK', 'acha', 'नमस्कार', 'ना', 'bonjour', 'こんにちは'])
def test_mixed_ambiguous_unsupported_and_nonlinguistic_remain_text(text: str) -> None:
    tr = translate_texts([text], prefer_neural=False)
    assert tr.translations == [text] and not tr.can_gloss(0)
    assert tr.warnings and tr.cue_language_routes[0].status != 'ready'


@pytest.mark.parametrize('text', ['Hello friend', 'My name is Ved Dakhode.', 'Quantum', 'I need to open the main door.', 'Aarav', 'My friend José.', 'José'])
def test_english_phrases_and_names_not_blocked(text: str) -> None:
    result = translate_texts([text], prefer_neural=False)
    assert result.translation_backend == 'identity_en'
    assert result.translations == [text] and result.can_gloss(0)


def test_explicit_override_and_roman_tag_do_not_feed_native_mt() -> None:
    assert normalize_language_tag('hin_Latn') == 'hin_Deva'
    assert normalize_language_tag('mar-latn') == 'mar_Deva'
    assert translate_texts(['OK'], source_lang='en', prefer_neural=False).can_gloss(0)
    assert not translate_texts(['mujhe paani chahiye'], source_lang='hin_Latn', prefer_neural=False).can_gloss(0)
    assert not translate_texts(['mujhe paani chahiye'], source_lang='hi', prefer_neural=False).can_gloss(0)
    assert not translate_texts(['मैं घर जाऊँगा'], source_lang='en', prefer_neural=False).can_gloss(0)


def test_indiclid_raw_confidence_roman_and_unsupported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(translate, '_try_indiclid', lambda _: ('hin_Latn', 0.93))
    r = translate_texts(['mera dil'], prefer_neural=True)
    assert r.source_language == 'hin_Deva' and not r.can_gloss(0)
    assert r.cue_language_routes[0].raw_label == 'hin_Latn'
    assert r.cue_language_routes[0].confidence == 0.93
    assert r.cue_language_routes[0].detector_backend == 'indiclid'
    monkeypatch.setattr(translate, '_try_indiclid', lambda _: ('eng_Latn', 0.40))
    r = translate_texts(['Unknown name'], prefer_neural=True)
    assert not r.can_gloss(0) and r.cue_language_routes[0].confidence == 0.4
    monkeypatch.setattr(translate, '_try_indiclid', lambda _: ('fra_Latn', 0.99))
    r = translate_texts(['Bonjour les amis'], prefer_neural=True)
    assert not r.can_gloss(0) and r.cue_language_routes[0].raw_label == 'fra_Latn'


def test_per_cue_native_batches_preserve_order_count_and_repeat(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    def fake(texts, lang):
        calls.append((texts,lang)); return [f'{lang} {i}' for i,_ in enumerate(texts)],None
    monkeypatch.setattr(translate, '_try_indiclid', lambda _: None)
    monkeypatch.setattr(translate, '_try_indictrans2', fake)
    texts = ['Hello!', 'मैं आज घर नहीं जाऊँगा।', 'நன்றி', 'Hello!', 'मैं आज घर नहीं जाऊँगा।', 'mujhe paani chahiye']
    result = translate_texts(texts, prefer_neural=True)
    assert result.source_language == 'mul'
    assert result.translations == ['Hello!','hin_Deva 0','tam_Taml 0','Hello!','hin_Deva 1',texts[-1]]
    assert result.cue_translation_available == [True,True,True,True,True,False]
    assert calls == [([texts[1],texts[4]],'hin_Deva'),([texts[2]],'tam_Taml')]
    assert result.cue_translation_backends == ['identity_en','indictrans2','indictrans2','identity_en','indictrans2','passthrough_demo']


def test_bad_neural_group_does_not_corrupt_other_group(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(translate, '_try_indiclid', lambda _: None)
    monkeypatch.setattr(translate, '_try_indictrans2', lambda texts,lang: ([],None) if lang == 'hin_Deva' else (['OK'],None))
    r = translate_texts(['Hello', 'मैं आज घर नहीं जाऊँगा।', 'நன்றி'], prefer_neural=True)
    assert r.translations == ['Hello','मैं आज घर नहीं जाऊँगा।','OK']
    assert r.cue_translation_available == [True, False, True]
    assert any('invalid cue count' in w for w in r.warnings)


def test_api_plan_and_stream_never_sign_unavailable_cues() -> None:
    pytest.importorskip('fastapi')
    from fastapi.testclient import TestClient
    from isl_caption.api import create_app
    from isl_caption.streaming import StreamingClauseBuffer
    client=TestClient(create_app())
    source='1\n00:00:00,000 --> 00:00:02,000\nHello!\n\n2\n00:00:02,100 --> 00:00:03,500\nmujhe paani chahiye\n\n3\n00:00:03,700 --> 00:00:05,000\nनमस्ते\n'
    r=client.post('/api/translate',json={'text':source,'format':'srt','prefer_neural':False})
    assert r.status_code==200,r.text
    j=r.json(); assert j['source_language']=='mul'
    assert len(j['cues'])==len(j['cue_language_routes'])==3
    assert [c['source_text'] for c in j['cues']]==['Hello!','mujhe paani chahiye','नमस्ते']
    assert [x['language'] for x in j['cue_language_routes']]==['eng_Latn','hin_Deva','hin_Deva']
    assert [x['translation_available'] for x in j['cue_language_routes']]==[True,False,True]
    assert [x['cue_id'] for x in j['cue_language_routes']]==[c['id'] for c in j['cues']]
    assert j['cues'][1]['start_sec']==2.1 and j['cues'][1]['end_sec']==3.5
    assert j['cues'][1]['english_text']=='' and j['cues'][1]['gloss_tokens']==[]
    plan=client.post('/api/plan',json={'text':source,'format':'srt','prefer_neural':False,'fps':10})
    assert plan.status_code==200,plan.text
    assert plan.json()['cues'][1]['gloss_tokens']==[]
    stream=StreamingClauseBuffer(prefer_neural=False)
    result=stream.push('mujhe paani chahiye.',timestamp=0)
    assert result.emitted[0].source_text=='mujhe paani chahiye.'
    assert result.emitted[0].english_text=='' and result.emitted[0].gloss_tokens==[]
