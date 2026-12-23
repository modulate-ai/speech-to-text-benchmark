import json

import benchmark


def test_load_cache_skips_blank_and_truncated_lines(tmp_path, monkeypatch, capsys):
    cache_file = tmp_path / "call_cache.jsonl"
    valid_1 = {"engine": "velma", "dataset": "librispeech", "id": "a", "repeat": 0}
    valid_2 = {"engine": "deepgram", "dataset": "librispeech", "id": "b", "repeat": 0}
    lines = [json.dumps(valid_1), "", '{"engine": "velma", "da', json.dumps(valid_2)]
    cache_file.write_text("\n".join(lines) + "\n")
    monkeypatch.setattr(benchmark, "CACHE", cache_file)

    cache = benchmark.load_cache()

    assert cache == {
        ("velma", "librispeech", "a", 0): valid_1,
        ("deepgram", "librispeech", "b", 0): valid_2,
    }
    assert "line 3" in capsys.readouterr().err


def test_load_cache_missing_file_returns_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, "CACHE", tmp_path / "call_cache.jsonl")

    assert benchmark.load_cache() == {}