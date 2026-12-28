"""Synthetic optional-loader doubles only; never load a model, use a network or credential."""
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
import sys

import pytest

from isl_caption import translate


@pytest.fixture
def mocked_backends(monkeypatch):
    for var in ("INDICTRANS2_MODEL_DIR", "INDICTRANS2_CT2_DIR", "INDICTRANS2_TOKENIZER",
                "INDICTRANS2_AUTO_DOWNLOAD", "HF_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HF_TOKEN", "synthetic-secret-not-a-token")
    calls = []

    class Inputs(dict):
        def to(self, device):
            return self

    class Tokenizer:
        def encode(self, text): return [1]
        def convert_ids_to_tokens(self, ids): return ["test"]
        def convert_tokens_to_ids(self, tokens): return [1]
        def decode(self, ids, **kw): return "synthetic output"
        def __call__(self, batch, **kw): return Inputs(input_ids=batch)
        def batch_decode(self, result, **kw): return ["synthetic output"] * len(result)

    class MT:
        def to(self, device): return self
        def eval(self): return self
        def generate(self, input_ids, **kw): return input_ids

    class Processor:
        def __init__(self, **kw): pass
        def preprocess_batch(self, texts, **kw): return texts
        def postprocess_batch(self, texts, **kw): return texts

    class CT2:
        def translate_batch(self, tokens, **kw):
            return [SimpleNamespace(hypotheses=[["test"]]) for _ in tokens]

    def tokenizer_loader(target, **kw):
        calls.append(("tokenizer", target, kw)); return Tokenizer()

    def model_loader(target, **kw):
        calls.append(("model", target, kw)); return MT()

    def ct2_loader(target, **kw):
        calls.append(("ct2", target, kw)); return CT2()

    modules = {
        "IndicTransToolkit": {"IndicProcessor": Processor},
        "transformers": {"AutoTokenizer": SimpleNamespace(from_pretrained=tokenizer_loader),
                         "AutoModelForSeq2SeqLM": SimpleNamespace(from_pretrained=model_loader)},
        "ctranslate2": {"Translator": ct2_loader},
        "torch": {"cuda": SimpleNamespace(is_available=lambda: False), "inference_mode": nullcontext},
    }
    for name, attrs in modules.items():
        module = ModuleType(name); module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    return calls


def try_mt():
    return translate._try_indictrans2(["original synthetic cue A", "original synthetic cue B"], "hin_Deva")


@pytest.mark.parametrize("setting", ["missing_dir", "remote_id", "file"])
@pytest.mark.parametrize("auto_flag", [None, "0", "false"])
def test_invalid_transformer_config_never_invokes_loader(mocked_backends, monkeypatch, tmp_path, setting, auto_flag):
    target = str(tmp_path / "sensitive-missing-dir")
    if setting == "remote_id": target = "invented-account/unpinned-model"
    elif setting == "file":
        path = tmp_path / "not-a-model-dir"; path.write_text("synthetic"); target = str(path)
    monkeypatch.setenv("INDICTRANS2_MODEL_DIR", target)
    if auto_flag is not None: monkeypatch.setenv("INDICTRANS2_AUTO_DOWNLOAD", auto_flag)
    assert not translate.is_neural_translation_available()
    result, warning = try_mt()
    assert result is None and "mt_local_config_invalid" in warning
    assert target not in warning and "synthetic-secret-not-a-token" not in warning
    assert mocked_backends == []


@pytest.mark.parametrize("setting", ["missing_dir", "remote_id", "file", "empty"])
def test_invalid_ct2_tokenizer_never_invokes_loader(mocked_backends, monkeypatch, tmp_path, setting):
    model = tmp_path / "ct2"; model.mkdir()
    target = str(tmp_path / "missing-tokenizer")
    if setting == "remote_id": target = "invented-account/unpinned-tokenizer"
    elif setting == "file":
        path = tmp_path / "tokenizer.json"; path.write_text("synthetic"); target = str(path)
    elif setting == "empty": target = ""
    monkeypatch.setenv("INDICTRANS2_CT2_DIR", str(model))
    monkeypatch.setenv("INDICTRANS2_TOKENIZER", target)
    assert not translate.is_neural_translation_available()
    result, warning = try_mt()
    assert result is None and "mt_local_config_invalid" in warning
    if target: assert target not in warning
    assert str(model) not in warning and "synthetic-secret-not-a-token" not in warning
    assert mocked_backends == []


def test_no_config_uses_no_neural_loader(mocked_backends):
    assert not translate.is_neural_translation_available()
    assert try_mt() == (None, None)
    assert mocked_backends == []


@pytest.mark.parametrize("backend", ["transformers", "ct2-default-tokenizer", "ct2-dedicated-tokenizer"])
def test_existing_local_config_passes_offline_options_and_no_token(mocked_backends, monkeypatch, tmp_path, backend):
    model = tmp_path / "model"; model.mkdir()
    tokenizer = model
    # Use a relative, existing path to prove resolved local targets.
    monkeypatch.chdir(tmp_path)
    if backend == "transformers":
        monkeypatch.setenv("INDICTRANS2_MODEL_DIR", "model")
    else:
        monkeypatch.setenv("INDICTRANS2_CT2_DIR", "model")
        if backend == "ct2-dedicated-tokenizer":
            tokenizer = tmp_path / "tokenizer"; tokenizer.mkdir()
            monkeypatch.setenv("INDICTRANS2_TOKENIZER", "tokenizer")
    assert translate.is_neural_translation_available()
    assert mocked_backends == []
    assert try_mt() == (["synthetic output", "synthetic output"], None)
    assert mocked_backends[0] == ("tokenizer", str(tokenizer.resolve()),
        {"trust_remote_code": True, "token": False, "local_files_only": True})
    if backend == "transformers":
        assert mocked_backends[1] == ("model", str(model.resolve()),
            {"trust_remote_code": True, "token": False, "local_files_only": True})
    else:
        assert mocked_backends[1] == ("ct2", str(model.resolve()), {"device":"cpu", "compute_type":"int8"})


def test_invalid_ct2_dir_preserves_existing_transformer_fallback(mocked_backends, monkeypatch, tmp_path):
    model = tmp_path / "model"; model.mkdir()
    monkeypatch.setenv("INDICTRANS2_MODEL_DIR", str(model))
    monkeypatch.setenv("INDICTRANS2_CT2_DIR", str(tmp_path / "missing"))
    assert translate.is_neural_translation_available()
    assert try_mt() == (["synthetic output", "synthetic output"], None)
    assert [call[0] for call in mocked_backends] == ["tokenizer", "model"]


def test_selected_ct2_capability_does_not_claim_transformer_fallback_when_package_missing(mocked_backends, monkeypatch, tmp_path):
    model = tmp_path / "model"; model.mkdir()
    monkeypatch.setenv("INDICTRANS2_MODEL_DIR", str(model))
    monkeypatch.setenv("INDICTRANS2_CT2_DIR", str(model))
    monkeypatch.setitem(sys.modules, "ctranslate2", None)
    assert not translate.is_neural_translation_available()
    result, warning = try_mt()
    assert result is None and "mt_ct2_failed" in warning
    assert mocked_backends == []


@pytest.mark.parametrize("backend", ["default", "custom", "ct2"])
def test_explicit_opt_in_preserves_previous_targets_only_in_mocks(mocked_backends, monkeypatch, tmp_path, backend):
    monkeypatch.setenv("INDICTRANS2_AUTO_DOWNLOAD", "1")
    target = "ai4bharat/indictrans2-indic-en-dist-200M"
    if backend == "custom":
        target = "invented-account/explicit-opt-in"
        monkeypatch.setenv("INDICTRANS2_MODEL_DIR", target)
    elif backend == "ct2":
        model = tmp_path / "ct2"; model.mkdir()
        target = "invented-account/explicit-tokenizer-opt-in"
        monkeypatch.setenv("INDICTRANS2_CT2_DIR", str(model))
        monkeypatch.setenv("INDICTRANS2_TOKENIZER", target)
    assert translate.is_neural_translation_available() and not mocked_backends
    assert try_mt() == (["synthetic output", "synthetic output"], None)
    assert mocked_backends[0] == ("tokenizer", target, {"trust_remote_code":True,"token":"synthetic-secret-not-a-token"})
    if backend != "ct2":
        assert mocked_backends[1][1:] == mocked_backends[0][1:]


def test_original_text_only_and_demo_fallback_preserved(mocked_backends, monkeypatch):
    monkeypatch.setenv("INDICTRANS2_MODEL_DIR", "invented-account/unpinned-model")
    result = translate.translate_texts(["नमस्ते", "मैं एक अनजान वाक्य लिख रहा हूँ"], source_lang="hin_Deva")
    assert result.cue_translation_backends == ["heuristic_fallback", "heuristic_fallback"]
    assert result.can_gloss(0) and not result.can_gloss(1)
    assert result.translations[1] == "मैं एक अनजान वाक्य लिख रहा हूँ"
    assert mocked_backends == []
    assert any("mt_local_config_invalid" in warning for warning in result.warnings)


def test_remote_ct2_model_identifier_does_not_trigger_any_loader(mocked_backends, monkeypatch):
    monkeypatch.setenv("INDICTRANS2_CT2_DIR", "invented-account/remote-ct2")
    assert not translate.is_neural_translation_available()
    result, warning = try_mt()
    assert result is None and "mt_local_config_invalid" in warning
    assert mocked_backends == []


def test_runtime_health_does_not_claim_invalid_mt_config_or_disclose_target(mocked_backends, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from isl_caption.api import create_app
    marker = "invented-private-namespace/nonlocal-model"
    monkeypatch.setenv("INDICTRANS2_MODEL_DIR", marker)
    with TestClient(create_app()) as client:
        response = client.get("/api/health")
    assert response.status_code == 200 and not response.json()["translation_neural_available"]
    assert marker not in response.text and "synthetic-secret-not-a-token" not in response.text
    assert mocked_backends == []
