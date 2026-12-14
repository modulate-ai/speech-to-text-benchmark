# Contributing

Thanks for helping. Small, focused changes are easiest to review.

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate   # Python 3.10 or newer
pip install -r requirements.txt
python -m pytest -q
```

The tests use fake text and need no API key and no network. If you only want to run them, `pip install pytest jiwer python-dotenv requests num2words whisper-normalizer numpy scipy soundfile` is enough (this is what CI installs). The full `requirements.txt` adds torch, transformers, matplotlib and datasets for the local engines, charts and dataset download.

## Ground rules

- **Keys come from the environment only.** Never commit a key or a `.env`. A new engine's key goes in `.env.example` with the engine and where to get it, as the existing entries do.
- **Same audio, same scoring.** Every engine is scored through `scoring/normalize.py` and `scoring/wer.py`. A change to normalisation changes every number, so re-run `python benchmark.py --report` and commit the regenerated `results/`, and add a test for the new rule.
- **Do not guess prices, model names or parameters.** Link the provider page for anything you put in the engines table in the README.
- **A new engine** is one file in `engines/` that subclasses `Engine` (`engines/base.py`), is registered in `engines/__init__.py`, and has a row in the README engines table. A missing key raises `EngineNotConfigured`. An error that should stop the whole run (credits gone, bad token) raises `FatalEngineError`. Add a test with the network stubbed.
- **Results need provenance.** If you add or change result files, say which machine, date and `--repeats` value you used. Do not hand-edit `results/`.
- **Datasets stay small and reproducible.** Audio is downloaded on demand and git-ignored. Only manifests are committed.

## Pull requests

Say what changed and why, and paste the output of `python -m pytest -q`. Add a line under `[Unreleased]` in `CHANGELOG.md`.
