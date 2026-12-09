"""envit5 and MADLAD: prefix correctness and direction integrity.

The prefix is a **silent-failure surface**. Omit it or get it wrong and the
model still emits fluent text — just not the translation that was asked for.
These tests exist because a wrong prefix is indistinguishable from a bad model
unless something checks it.
"""

from __future__ import annotations

import pytest


def _mt_available() -> bool:
    try:
        import transformers  # noqa: F401
    except Exception:
        return False
    return True


requires_mt = pytest.mark.skipif(not _mt_available(), reason="mt extra missing")


# --- prefix construction: no model needed ------------------------------------


def test_envit5_prefix_names_the_source_language():
    from onevoice.components.t5_mt import EnViT5MT

    assert EnViT5MT._build_prefix(None, "vi", "en") == "vi: "
    assert EnViT5MT._build_prefix(None, "en", "vi") == "en: "


def test_envit5_refuses_a_direction_it_cannot_serve():
    """Fluent Chinese from an en<->vi model would be worse than an error."""
    from onevoice.components.t5_mt import EnViT5MT

    with pytest.raises(ValueError, match="envit5 supports only"):
        EnViT5MT._build_prefix(None, "vi", "zh")
    with pytest.raises(ValueError, match="source"):
        EnViT5MT._build_prefix(None, "zh", "en")


def test_madlad_prefix_is_the_TARGET_token_not_the_source():
    """MADLAD selects direction by target token; using the source would
    translate the wrong way while looking perfectly fluent."""
    from onevoice.components.t5_mt import MadladMT

    assert MadladMT._build_prefix(None, "vi", "en") == "<2en> "
    assert MadladMT._build_prefix(None, "en", "vi") == "<2vi> "
    assert MadladMT._build_prefix(None, "vi", "zh") == "<2zh> "
    assert MadladMT._build_prefix(None, "vi", "ko") == "<2ko> "


def test_madlad_refuses_an_unmapped_target():
    from onevoice.components.t5_mt import MadladMT

    with pytest.raises(ValueError, match="no MADLAD target token"):
        MadladMT._build_prefix(None, "vi", "th")


def test_prefix_is_recorded_in_invocation_provenance():
    """A run whose prefix was wrong must be diagnosable from its record."""
    import inspect

    from onevoice.components import t5_mt

    src = inspect.getsource(t5_mt._T5MT._provenance)
    assert '"prefix": self._prefix' in src


class _NoGrad:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakeTorch:
    @staticmethod
    def no_grad():
        return _NoGrad()


class _FakeTokenizer:
    def __call__(self, *args, **kwargs):
        return {}

    def batch_decode(self, *args, **kwargs):
        return ["vi: Xin chào"]


class _FakeModel:
    def generate(self, **kwargs):
        return []


def test_flush_strips_the_target_tag_before_it_reaches_tts():
    """envit5 echoes `vi: `; that tag must not be spoken or scored."""
    from onevoice.components.t5_mt import EnViT5MT

    mt = object.__new__(EnViT5MT)
    mt._flushed = False
    mt._segments = ["hello"]
    mt._prefix = "en: "
    mt._tokenizer = _FakeTokenizer()
    mt._model = _FakeModel()
    mt._torch = _FakeTorch()

    events = mt.flush()

    assert [event.text for event in events] == ["Xin chào"]


def test_push_does_not_write_to_stdout(capsys):
    """Diagnostics must go through logging, never unconditional print()."""
    from onevoice.components.t5_mt import EnViT5MT

    mt = object.__new__(EnViT5MT)
    mt._flushed = False
    mt._segments = []

    mt.push("Xin chào", is_final=True)

    assert capsys.readouterr().out == ""


def test_flush_with_no_segments_does_not_write_to_stdout(capsys):
    from onevoice.components.t5_mt import EnViT5MT

    mt = object.__new__(EnViT5MT)
    mt._flushed = False
    mt._segments = []

    assert list(mt.flush()) == []
    assert capsys.readouterr().out == ""


# --- direction integrity: needs the real models ------------------------------


@requires_mt
@pytest.mark.slow
def test_envit5_translates_vi_to_en_and_not_the_reverse():
    from onevoice.components.t5_mt import EnViT5MT

    mt = EnViT5MT(src_lang="vi", tgt_lang="en")
    mt.push("Xin chào, bạn khỏe không?", is_final=True)
    out = list(mt.flush())[0].text.lower()
    # English output contains ASCII words and no Vietnamese diacritics.
    assert any(w in out for w in ("hello", "hi", "how are you")), out
    assert "xin chào" not in out, out


@requires_mt
@pytest.mark.slow
def test_madlad_target_token_actually_switches_language():
    """The decisive check: same source, two targets, two different outputs."""
    from onevoice.components.t5_mt import MadladMT

    src = "Xin chào, bạn khỏe không?"
    outs = {}
    for tgt in ("en", "zh"):
        mt = MadladMT(model_name="google/madlad400-3b-mt", src_lang="vi", tgt_lang=tgt)
        mt.push(src, is_final=True)
        outs[tgt] = list(mt.flush())[0].text
    assert outs["en"] != outs["zh"], outs
    # Chinese output should contain CJK; English should not.
    assert any("一" <= c <= "鿿" for c in outs["zh"]), outs["zh"]
    assert not any("一" <= c <= "鿿" for c in outs["en"]), outs["en"]


# --- output-format handling (found by smoke test, before scoring) ------------


def test_envit5_output_tag_is_stripped():
    """envit5 echoes its target tag: 'en: Hello, how are you?'.

    Scoring that against a clean reference would penalise the model for its
    own output format -- the same class of error as raw WER penalising Whisper
    for punctuation (D49). Fixed in the wrapper; the corpus is untouched.
    """
    from onevoice.components.t5_mt import EnViT5MT

    assert EnViT5MT._clean(None, "en: Hello, how are you?") == "Hello, how are you?"
    assert EnViT5MT._clean(None, "vi: Chào bạn") == "Chào bạn"


def test_stripping_does_not_eat_legitimate_content():
    """A translation that merely begins with those letters must survive."""
    from onevoice.components.t5_mt import EnViT5MT

    assert EnViT5MT._clean(None, "entire village was flooded") == (
        "entire village was flooded"
    )
    assert EnViT5MT._clean(None, "vietnam is large") == "vietnam is large"


def test_madlad_does_not_strip_by_default():
    """MADLAD is not known to echo a tag; stripping blindly could remove
    content. Default behaviour is to leave output alone."""
    from onevoice.components.t5_mt import MadladMT

    assert MadladMT._clean(None, "<2en> something") == "<2en> something"


# --- CTranslate2 backend (pre-deploy optimisation, 2026-11-22) ---------------


class _FakeCt2Tokenizer:
    def encode(self, text):
        self.encoded = text
        return [7, 8, 1]

    def convert_ids_to_tokens(self, ids):
        return [f"t{i}" for i in ids]

    def convert_tokens_to_ids(self, tokens):
        return [int(t[1:]) for t in tokens]

    def decode(self, ids, skip_special_tokens=False):
        return "en: Hello there"


class _FakeTranslator:
    def translate_batch(self, batch, **kwargs):
        self.batch, self.kwargs = batch, kwargs

        class _Result:
            hypotheses = [["t5", "t6"]]

        return [_Result()]


def _ct2_mt():
    from onevoice.components.t5_mt import EnViT5MT

    mt = object.__new__(EnViT5MT)
    mt._flushed = False
    mt._segments = ["xin chào"]
    mt._prefix = "vi: "
    mt._tokenizer = _FakeCt2Tokenizer()
    mt._translator = _FakeTranslator()
    mt._model = None
    return mt


def test_ct2_flush_translates_prefixed_source_greedily_and_strips_tag():
    """The CT2 path must keep the prefix, decode greedily like HF generate()
    (Stage 0: 22/22 identical only at beam 1) and strip the echoed tag."""
    mt = _ct2_mt()

    events = mt.flush()

    assert [e.text for e in events] == ["Hello there"]
    assert mt._tokenizer.encoded == "vi: xin chào"
    assert mt._translator.batch == [["t7", "t8", "t1"]]
    assert mt._translator.kwargs["beam_size"] == 1
    assert mt._translator.kwargs["max_decoding_length"] == 512


def test_ct2_backend_is_recorded_in_provenance():
    """A CT2 run and an HF run must be distinguishable from metadata alone."""
    from types import SimpleNamespace

    mt = _ct2_mt()
    mt._model_name = "VietAI/envit5-translation"
    mt._src_lang, mt._tgt_lang = "vi", "en"
    mt._ct2_model_dir = "models/envit5-ct2-float32"
    mt._compute_type = "float32"
    mt._hub_config_holder = SimpleNamespace(
        config=SimpleNamespace(_commit_hash="abc1234def")
    )

    prov = mt.provenance()

    assert prov["commit_hash"] == "abc1234def"
    assert prov["invocation"]["backend"] == "ct2"
    assert prov["invocation"]["compute_type"] == "float32"
    assert prov["invocation"]["ct2_model_dir"] == "models/envit5-ct2-float32"


def _record_translator(monkeypatch):
    ct2 = pytest.importorskip("ctranslate2")
    pytest.importorskip("transformers")
    from types import SimpleNamespace

    import transformers

    calls: list[dict] = []

    class _Recorder:
        def __init__(self, *args, **kwargs):
            calls.append(kwargs)

    monkeypatch.setattr(ct2, "Translator", _Recorder)
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda *a, **k: _FakeCt2Tokenizer()),
    )
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        staticmethod(lambda *a, **k: SimpleNamespace(_commit_hash="abc1234")),
    )
    return calls


def test_ct2_intra_threads_passed(monkeypatch):
    from onevoice.components.t5_mt import EnViT5MT

    calls = _record_translator(monkeypatch)

    mt = EnViT5MT(ct2_model_dir="x", intra_threads=2)

    assert calls[-1]["intra_threads"] == 2
    assert mt.provenance()["invocation"]["intra_threads"] == 2


def test_ct2_intra_threads_default_is_zero(monkeypatch):
    from onevoice.components.t5_mt import EnViT5MT

    calls = _record_translator(monkeypatch)

    EnViT5MT(ct2_model_dir="x")

    assert calls[-1]["intra_threads"] == 0


def test_hf_backend_is_recorded_in_provenance():
    from types import SimpleNamespace

    from onevoice.components.t5_mt import EnViT5MT

    mt = object.__new__(EnViT5MT)
    mt._model_name = "VietAI/envit5-translation"
    mt._src_lang, mt._tgt_lang = "vi", "en"
    mt._prefix = "vi: "
    mt._ct2_model_dir = None
    mt._compute_type = None
    mt._model = SimpleNamespace(config=SimpleNamespace(_commit_hash="abc1234def"))

    prov = mt.provenance()

    assert prov["invocation"]["backend"] == "hf"
    assert "ct2_model_dir" not in prov["invocation"]


@requires_mt
@pytest.mark.slow
def test_ct2_float32_matches_hf_output():
    """Stage 0 found CT2 float32 byte-identical to HF on fixed 22; keep it so."""
    from pathlib import Path

    pytest.importorskip("ctranslate2")
    ct2_dir = Path("models/envit5-ct2-float32")
    if not ct2_dir.exists():
        pytest.skip("convert first: scripts/convert_envit5_to_ct2.py")
    from onevoice.components.t5_mt import EnViT5MT

    src = "xe buýt số 403 thường xuyên chạy đến trung tâm thành phố"
    outs = []
    for kwargs in ({}, {"ct2_model_dir": str(ct2_dir), "compute_type": "float32"}):
        mt = EnViT5MT(**kwargs)
        mt.push(src, is_final=True)
        outs.append(list(mt.flush())[0].text)
    assert outs[0] == outs[1], outs


def test_hf_params_hash_is_unchanged_by_the_ct2_option():
    """Archived HF runs must keep their params_hash (run comparability)."""
    from types import SimpleNamespace

    from onevoice.components.t5_mt import EnViT5MT
    from onevoice.provenance import params_hash

    mt = object.__new__(EnViT5MT)
    mt._model_name = "VietAI/envit5-translation"
    mt._src_lang, mt._tgt_lang = "vi", "en"
    mt._prefix = "vi: "
    mt._ct2_model_dir = None
    mt._compute_type = None
    mt._model = SimpleNamespace(config=SimpleNamespace(_commit_hash="abc1234def"))

    expected = params_hash(
        {"model_name": "VietAI/envit5-translation", "src_lang": "vi", "tgt_lang": "en"}
    )
    assert mt.provenance()["params_hash"] == expected


# --- decode cap & Local Agreement LA-2 (opt-in) ------------------------------


def _fake_envit5_ct2(monkeypatch: pytest.MonkeyPatch, replies: list[list[str]]):
    import sys
    import types

    calls: list[dict] = []
    idx = {"i": 0}

    class FakeRes:
        def __init__(self, tokens: list[str]) -> None:
            self.hypotheses = [tokens]

    class FakeTranslator:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def translate_batch(self, source, **kwargs):
            calls.append({"source": source, **kwargs})
            toks = replies[min(idx["i"], len(replies) - 1)]
            idx["i"] += 1
            return [FakeRes(toks)]

    ct2_mod = types.ModuleType("ctranslate2")
    ct2_mod.Translator = FakeTranslator
    monkeypatch.setitem(sys.modules, "ctranslate2", ct2_mod)

    class FakeTok:
        def encode(self, text: str) -> list[int]:
            return list(range(len(text.split())))

        def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
            return [f"t{i}" for i in ids]

        def convert_tokens_to_ids(self, toks: list[str]) -> list[int]:
            return list(range(len(toks)))

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return " ".join(f"w{i}" for i in ids)

    import transformers

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda *a, **k: FakeTok()),
    )
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        staticmethod(lambda *a, **k: object()),
    )
    return calls


def test_max_length_ratio_caps_ct2_decoding(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake_envit5_ct2(monkeypatch, [["en:", "a", "b"]])
    from onevoice.components.t5_mt import EnViT5MT

    mt = EnViT5MT(
        src_lang="vi",
        tgt_lang="en",
        ct2_model_dir="models/fake",
        max_length_ratio=3.0,
    )
    mt.push("một hai ba bốn năm")
    mt.flush()
    assert calls[0]["max_decoding_length"] == 32

    mt.reset()
    mt.push(" ".join(["từ"] * 30))
    mt.flush()
    assert calls[1]["max_decoding_length"] == 93


def test_local_agreement_requires_ct2(monkeypatch: pytest.MonkeyPatch) -> None:
    import transformers

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda *a, **k: _FakeTokenizer()),
    )
    monkeypatch.setattr(
        transformers.AutoModelForSeq2SeqLM,
        "from_pretrained",
        staticmethod(lambda *a, **k: _FakeModel()),
    )
    from onevoice.components.t5_mt import EnViT5MT

    with pytest.raises(ValueError, match="local_agreement requires ct2_model_dir"):
        EnViT5MT(src_lang="vi", tgt_lang="en", local_agreement=True)


def test_local_agreement_emits_lcp_deltas_without_flicker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _fake_envit5_ct2(
        monkeypatch,
        [
            ["▁Today", "▁is"],
            ["▁Today", "▁is", "▁nice"],
            ["▁Today", "▁is", "▁nice", "."],
        ],
    )
    from onevoice.components.t5_mt import EnViT5MT

    mt = EnViT5MT(
        src_lang="vi",
        tgt_lang="en",
        ct2_model_dir="models/fake",
        local_agreement=True,
    )
    mt._tokenizer.decode = lambda ids, skip_special_tokens=True: " ".join(
        ["Today", "is", "nice", "."][: len(ids)]
    )

    assert mt.push("hôm nay") == []
    ev1 = mt.push("trời đẹp")
    assert len(ev1) == 1
    assert ev1[0].is_final is False
    assert ev1[0].text == "Today is"

    ev2 = mt.flush()
    assert len(ev2) == 1
    assert ev2[0].is_final is True
    assert ev2[0].text == "nice ."
    assert calls[2]["target_prefix"] == [["▁Today", "▁is"]]

    mt.reset()
    assert mt._committed_tokens == []
    assert mt._prev_hyp_tokens is None
    assert mt._emitted_text == ""


def test_envit5_la2_min_commit_words_holds_short_deltas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_envit5_ct2(
        monkeypatch,
        [
            ["▁Today", "▁is"],
            ["▁Today", "▁is", "▁very"],
            ["▁Today", "▁is", "▁very", "▁nice"],
            ["▁Today", "▁is", "▁very", "▁nice", "."],
        ],
    )
    from onevoice.components.t5_mt import EnViT5MT

    mt = EnViT5MT(
        src_lang="vi",
        tgt_lang="en",
        ct2_model_dir="models/fake",
        local_agreement=True,
        min_commit_words=3,
    )
    mt._tokenizer.decode = lambda ids, skip_special_tokens=True: " ".join(
        ["Today", "is", "very", "nice", "."][: len(ids)]
    )

    assert mt.push("hôm nay") == []
    # Only 2 words agreed ("Today is") < min_commit_words=3 -> held back
    assert mt.push("trời") == []
    # Now 3 words agreed ("Today is very") -> emitted
    ev = mt.push("rất đẹp")
    assert len(ev) == 1
    assert ev[0].is_final is False
    assert ev[0].text == "Today is very"

    tail = mt.flush()
    assert len(tail) == 1
    assert tail[0].is_final is True
    assert tail[0].text == "nice ."


def test_envit5_clean_strips_bare_lang_tag() -> None:
    from onevoice.components.t5_mt import EnViT5MT

    assert EnViT5MT._clean(None, "en:") == ""
    assert EnViT5MT._clean(None, "vi:") == ""


def test_envit5_la2_does_not_commit_bare_lang_tag_or_midword_or_trailing_period(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_envit5_ct2(
        monkeypatch,
        [
            ["▁en", ":", "▁Today", "▁ch"],
            ["▁en", ":", "▁Today", "▁ch", "akras", "."],
            ["▁en", ":", "▁Today", "▁chakras", "."],
        ],
    )
    from onevoice.components.t5_mt import EnViT5MT

    mt = EnViT5MT(
        src_lang="vi",
        tgt_lang="en",
        ct2_model_dir="models/fake",
        local_agreement=True,
        min_commit_words=1,
    )

    def _decode(ids, skip_special_tokens=True):
        if len(ids) == 5:
            return "en: Today chakras."
        toks = ["en", ":", "Today", "ch", "akras", "."][: len(ids)]
        return " ".join(toks).replace(" :", ":").replace(" .", ".")

    mt._tokenizer.decode = _decode

    assert mt.push("hôm nay") == []
    # Holds mid-word "▁ch" (before "akras") and strips bare "en:", emitting only "Today"
    ev = mt.push("luân xa")
    assert len(ev) == 1
    assert ev[0].text == "Today"
    assert ev[0].is_final is False

    tail = mt.flush()
    assert len(tail) == 1
    assert tail[0].is_final is True
    assert "chakras." in tail[0].text
