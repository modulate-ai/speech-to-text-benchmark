from unittest.mock import Mock

import pytest

from engines import deepgram


@pytest.fixture
def request_stub(tmp_path, monkeypatch):
    audio = tmp_path / "speech.wav"
    audio.write_bytes(b"fixture")
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test")
    post = Mock(return_value=Mock(status_code=200))
    monkeypatch.setattr(deepgram.requests, "post", post)
    return audio, post


@pytest.mark.parametrize("payload", [
    {},
    {"results": {"channels": []}},
    {"results": {"channels": [{"alternatives": []}]}},
    {"results": {"channels": [{"alternatives": [None]}]}},
    ValueError("invalid JSON"),
])
def test_unexpected_success_is_a_file_failure(request_stub, payload):
    audio, post = request_stub
    if isinstance(payload, ValueError):
        post.return_value.json.side_effect = payload
    else:
        post.return_value.json.return_value = payload

    with pytest.raises(RuntimeError, match="unexpected response") as exc:
        deepgram.Deepgram().transcribe(str(audio))

    assert str(audio) in str(exc.value)
    post.assert_called_once()


def test_success_preserves_transcript_and_metadata(request_stub):
    audio, post = request_stub
    data = {"results": {"channels": [{"alternatives": [{"transcript": "hello"}]}]},
            "metadata": {"duration": 1.2}}
    post.return_value.json.return_value = data

    result = deepgram.Deepgram().transcribe(str(audio))

    assert result.text == "hello"
    assert result.duration_s == 1.2
    assert result.raw == data
    post.assert_called_once()
