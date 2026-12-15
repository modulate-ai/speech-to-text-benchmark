"""Yoob-ASR-Pro v1 hosted speech-to-text (https://yoob.com).

Docs: https://app.yoob.com/public/docs/speech-to-text
POST https://tts-api.yoob.com/v1/audio/transcriptions (OpenAI-compatible multipart), header
`Authorization: Bearer <key>`, fields model=yoob-asr-pro-v1, language=en; transcript at `text`.
Price: Pro files $0.30 per audio hour (https://yoob.com/pricing).
"""
import os
import random
import time
from pathlib import Path

import requests

from .base import Engine, EngineNotConfigured, FatalEngineError, Transcription

API_URL = "https://tts-api.yoob.com/v1/audio/transcriptions"
API_MODEL = "yoob-asr-pro-v1"
API_PRICE_PER_HOUR = 0.30
RETRY_STATUS = {408, 429, 500, 502, 503, 504}
FATAL_STATUS = {401, 402, 403}


class YoobAsrPro(Engine):
    """Yoob-ASR-Pro v1 hosted batch transcription API."""

    name = "yoob"
    price_per_hour = API_PRICE_PER_HOUR

    def __init__(self, model: str = API_MODEL, max_retries: int = 5, timeout: float = 300):
        key = os.environ.get("YOOB_API_KEY")
        if not key:
            raise EngineNotConfigured("YOOB_API_KEY is not set (put it in .env; get a key at https://yoob.com)")
        self._key = key
        self.model = model
        self.endpoint = (os.environ.get("YOOB_API_URL") or API_URL).rstrip("/")
        self.price_per_hour = API_PRICE_PER_HOUR if model == API_MODEL else None
        self.max_retries = max_retries
        self.timeout = timeout

    def transcribe(self, audio_path: str) -> Transcription:
        path = Path(audio_path)
        audio_bytes = path.read_bytes()
        last = None
        for attempt in range(self.max_retries + 1):
            start = time.perf_counter()
            try:
                resp = requests.post(
                    self.endpoint,
                    headers={"Authorization": f"Bearer {self._key}"},
                    data={"model": self.model, "language": "en", "response_format": "json"},
                    files={"file": (path.name, audio_bytes)},
                    timeout=self.timeout,
                )
            except requests.RequestException as e:
                last = f"network error: {type(e).__name__}"
            else:
                latency = time.perf_counter() - start
                if resp.status_code == 200:
                    data = resp.json()
                    dur = data.get("duration")
                    return Transcription(text=(data.get("text") or "").strip(), latency_s=latency,
                                         duration_s=float(dur) if dur is not None else None, raw=data)
                if resp.status_code in FATAL_STATUS:
                    raise FatalEngineError(f"Yoob API returned HTTP {resp.status_code}: {resp.text[:200]}")
                last = f"HTTP {resp.status_code}: {resp.text[:200]}"
                if resp.status_code not in RETRY_STATUS:
                    break
            if attempt < self.max_retries:
                time.sleep(min(30, 2 ** attempt) + random.random())
        raise RuntimeError(f"Yoob API request failed for {audio_path}: {last}")
