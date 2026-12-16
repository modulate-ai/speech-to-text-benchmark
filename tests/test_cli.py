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


@pytest.mark.parametrize(("args", "expected"), [
    (["--engine", "velma", "--model", "velma"], ["--model must look like ENGINE=MODEL"]),
    (["--engine", "velma", "--model", "=multilingual"], ["--model must look like ENGINE=MODEL"]),
    (["--engine", "velma", "--model", "velma="], ["--model must look like ENGINE=MODEL"]),
    (["--engine", "deepgram", "--model", "velma=multilingual"], ["velma", "--engine"]),
    (["--engine", "velma", "--dataset", "libri"], ["libri", "librispeech", "voxpopuli", "commonvoice"]),
    (["--engine", "velma", "--dataset", "all", "librispeech"], ["--dataset all must be used by itself"]),
])
def test_invalid_benchmark_args_exit_before_loading_config(args, expected, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["benchmark.py", *args])

    def fail(*args, **kwargs):
        pytest.fail("invalid arguments must not load .env or run a benchmark")

    monkeypatch.setattr(benchmark, "load_dotenv", fail)
    monkeypatch.setattr(benchmark, "run_session", fail)

    with pytest.raises(SystemExit) as exc:
        benchmark.main()

    assert exc.value.code == 2
    error = capsys.readouterr().err.splitlines()[-1]
    assert all(text in error for text in expected)


def test_valid_dataset_without_manifest_suggests_download(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, "DATASETS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["benchmark.py", "--engine", "velma", "--dataset", "librispeech"])

    with pytest.raises(SystemExit) as exc:
        benchmark.main()

    assert exc.value.code == "No manifest for librispeech. Run: python download_datasets.py --dataset librispeech"


def test_valid_model_override_reaches_benchmark(tmp_path, monkeypatch):
    manifest = tmp_path / "manifests" / "librispeech.json"
    manifest.parent.mkdir()
    manifest.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(benchmark, "DATASETS", tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "benchmark.py", "--engine", "velma", "deepgram", "--dataset", "librispeech",
        "--model", "velma=multilingual", "--model", "deepgram=nova-3",
    ])
    sessions = []
    monkeypatch.setattr(benchmark, "run_session", lambda *args: sessions.append(args))
    monkeypatch.setattr(benchmark, "load_dotenv", lambda _path: None)
    monkeypatch.setattr(benchmark, "report", lambda: None)

    benchmark.main()

    assert sessions == [(["velma", "deepgram"], ["librispeech"], 20, 3,
                         {"velma": "multilingual", "deepgram": "nova-3"})]
