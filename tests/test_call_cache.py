import json

import benchmark


class _T:
    def __init__(self, text):
        self.text, self.latency_s, self.cost_usd = text, 0.1, None


class _Engine:
    def __init__(self, model, outcomes):
        self.model, self.outcomes = model, list(outcomes)

    def transcribe(self, path):
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return _T(out)


ENTRY = {"id": "f1", "file": "f1.wav"}


def _setup(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, "CACHE", tmp_path / "call_cache.jsonl")
    monkeypatch.setattr(benchmark, "DATASETS", tmp_path)


def _call(engine):
    return benchmark.call(engine, "velma", "ds", ENTRY, 0, benchmark.load_cache())


def test_cache_is_keyed_by_model_not_only_engine_name(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    _call(_Engine("A", ["from A"]))
    assert _call(_Engine("B", ["from B"]))["text"] == "from B"


def test_same_model_still_hits_the_cache(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    _call(_Engine("A", ["from A"]))
    assert _call(_Engine("A", []))["text"] == "from A"  # an engine call here would raise IndexError


def test_cached_failure_is_retried_on_resume(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    eng = _Engine("A", [RuntimeError("HTTP 503"), "ok"])
    assert _call(eng)["error"]
    rec = _call(eng)
    assert rec["error"] is None and rec["text"] == "ok"


def test_cache_line_without_model_is_not_reused(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    legacy = {"engine": "velma", "dataset": "ds", "id": "f1", "repeat": 0,
              "text": "unknown model", "latency_s": 0.1, "error": None}
    benchmark.CACHE.write_text(json.dumps(legacy) + "\n")
    assert _call(_Engine("A", ["fresh"]))["text"] == "fresh"
