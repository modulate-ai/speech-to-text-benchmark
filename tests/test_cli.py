import os
import subprocess
import sys
from pathlib import Path

import pytest

import benchmark
from engines import ENGINES

ROOT = Path(benchmark.__file__).resolve().parent
EXPECTED_ENGINES = [
    "velma: -",
    "deepgram: -",
    "assemblyai: -",
    "whisper_hf: USD 0.027 per audio hour",
    "moonshine_tiny (local): USD 0 per audio hour",
    "moonshine_base (local): USD 0 per audio hour",
    "chirp_3: USD 0.961 per audio hour",
    "mai_transcribe_2: USD 0.1 per audio hour",
    "whisper_cpp_tiny (local): USD 0 per audio hour",
    "whisper_cpp_base (local): USD 0 per audio hour",
    "oruk_fourier_2b: USD 0.48 per audio hour",
    "oruk_fourier_2b_local (local): USD 0 per audio hour",
]


def test_list_engines_uses_class_metadata_without_loading_env_or_constructing_engines(monkeypatch, capsys):
    def fail(*args, **kwargs):
        pytest.fail("listing engines must not load .env or construct an engine")

    monkeypatch.setattr(sys, "argv", ["benchmark.py", "--list-engines"])
    monkeypatch.setattr(benchmark, "load_dotenv", fail)
    for engine_cls in ENGINES.values():
        monkeypatch.setattr(engine_cls, "__init__", fail)

    benchmark.main()

    assert capsys.readouterr().out.splitlines() == EXPECTED_ENGINES


def test_list_engines_command_exits_successfully_without_api_keys():
    env = os.environ.copy()
    for key in ("VELMA_API_KEY", "DEEPGRAM_API_KEY", "ASSEMBLYAI_API_KEY", "HF_TOKEN",
                "OPENROUTER_API_KEY", "WHISPER_CPP_DIR", "ORUK_API_KEY"):
        env.pop(key, None)

    result = subprocess.run(
        [sys.executable, str(ROOT / "benchmark.py"), "--list-engines"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == EXPECTED_ENGINES


@pytest.mark.parametrize("option,value", [
    ("--repeats", "bad"),
    ("--repeats", "0"),
    ("--repeats", "-2"),
    ("--num-files", "0"),
    ("--num-files", "-1"),
])
def test_reject_invalid_counts(monkeypatch, capsys, option, value):
    monkeypatch.setattr(benchmark, "load_dotenv", lambda *args: pytest.fail("expected a parse error"))
    monkeypatch.setattr(sys, "argv", ["benchmark.py", "--engine", "velma", option, value])

    with pytest.raises(SystemExit) as exc:
        benchmark.main()

    assert exc.value.code == 2
    assert f"{option}: must be a positive integer" in capsys.readouterr().err


@pytest.mark.parametrize("args,expected", [
    ([], (20, 3)),
    (["--num-files", "1", "--repeats", "2"], (1, 2)),
])
def test_valid_counts_reach_session(monkeypatch, args, expected):
    calls = []
    monkeypatch.setattr(sys, "argv", ["benchmark.py", "--engine", "velma", *args])
    monkeypatch.setattr(benchmark, "run_session", lambda *args: calls.append(args))
    monkeypatch.setattr(benchmark, "report", lambda: None)

    benchmark.main()

    assert calls[0][2:4] == expected
