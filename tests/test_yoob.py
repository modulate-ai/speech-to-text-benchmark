"""Offline unit tests for the Yoob-ASR-Pro hosted engine (no network)."""
import numpy as np
import pytest
import soundfile as sf

from engines import ENGINES
from engines import yoob
from engines.base import EngineNotConfigured, FatalEngineError


class _Resp:
    def __init__(self, status, payload=None, text=""):
        self.status_code, self._payload, self.text = status, payload or {}, text

    def json(self):
        return self._payload


def _wav(tmp_path):
    p = tmp_path / "clip.wav"
    sf.write(str(p), np.zeros(1600, dtype=np.float32), 16000)
    return p


def test_registered_engine_metadata():
    assert ENGINES["yoob"] is yoob.YoobAsrPro
    assert yoob.YoobAsrPro.local is False
    assert yoob.YoobAsrPro.price_per_hour == pytest.approx(0.30)


def test_requires_api_key(monkeypatch):
    monkeypatch.delenv("YOOB_API_KEY", raising=False)
    with pytest.raises(EngineNotConfigured, match="YOOB_API_KEY"):
        yoob.YoobAsrPro()


def test_success_after_retry(tmp_path, monkeypatch):
    monkeypatch.setenv("YOOB_API_KEY", "yoob_test_dummy")
    monkeypatch.setattr(yoob.time, "sleep", lambda _: None)
    calls = []

    def fake_post(url, headers=None, data=None, files=None, timeout=None):
        calls.append((url, headers, data))
        return _Resp(503, text="busy") if len(calls) == 1 else _Resp(200, {"text": " hello world ", "duration": 0.1})

    monkeypatch.setattr(yoob.requests, "post", fake_post)
    out = yoob.YoobAsrPro().transcribe(str(_wav(tmp_path)))
    assert out.text == "hello world" and out.duration_s == pytest.approx(0.1)
    assert len(calls) == 2
    url, headers, data = calls[-1]
    assert url == yoob.API_URL and headers["Authorization"] == "Bearer yoob_test_dummy"
    assert data == {"model": "yoob-asr-pro-v1", "language": "en", "response_format": "json"}


def test_bad_key_is_fatal(tmp_path, monkeypatch):
    monkeypatch.setenv("YOOB_API_KEY", "bad")
    monkeypatch.setattr(yoob.requests, "post", lambda *a, **k: _Resp(401, text="unauthorized"))
    with pytest.raises(FatalEngineError):
        yoob.YoobAsrPro().transcribe(str(_wav(tmp_path)))
