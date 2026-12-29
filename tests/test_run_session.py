import json
from pathlib import Path

import pytest

import benchmark
from engines.base import Engine, Transcription


class Good(Engine):
    def transcribe(self, audio_path):
        return Transcription("hello world", 0.1)


class FailsFirst(Good):
    def transcribe(self, audio_path):
        if Path(audio_path).name == "a.wav":
            raise RuntimeError("sample failed")
        return super().transcribe(audio_path)


@pytest.fixture
def session(tmp_path, monkeypatch):
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    files = [{"id": name, "file": f"{name}.wav", "reference": "hello world", "duration_s": 2.5}
             for name in ("a", "b")]
    (manifests / "librispeech.json").write_text(json.dumps({"files": files}))
    results = tmp_path / "results"
    monkeypatch.setattr(benchmark, "DATASETS", tmp_path)
    monkeypatch.setattr(benchmark, "RESULTS", results)
    monkeypatch.setattr(benchmark, "CACHE", results / "call_cache.jsonl")
    monkeypatch.setattr(benchmark, "ENGINES", {"good": Good, "flaky": FailsFirst})
    return results


def test_all_files_excluded_names_the_dataset(session):
    with pytest.raises(SystemExit, match="librispeech"):
        benchmark.run_session(["good", "flaky"], ["librispeech"], 1, 1, {})
    assert not (session / "session.json").exists()
    assert not (session / "good_librispeech.json").exists()


def test_partial_exclusions_score_the_same_files_for_each_engine(session):
    summaries = benchmark.run_session(["good", "flaky"], ["librispeech"], 2, 1, {})
    assert {s["engine"] for s in summaries} == {"good", "flaky"}
    for summary in summaries:
        assert summary["files"] == 1
        assert summary["files_excluded"] == 1
        assert summary["wer_percent"] == 0.0


def test_successful_run_scores_all_files(session):
    summaries = benchmark.run_session(["good"], ["librispeech"], 2, 1, {})
    assert summaries[0]["files"] == 2
    assert summaries[0]["wer_percent"] == 0.0
    assert (session / "session.json").is_file()
