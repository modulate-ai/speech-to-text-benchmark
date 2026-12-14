# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- GitHub Actions workflow that runs the tests on pushes to `main` and on pull requests. It installs only the packages the tests import, so no torch download.
- `CONTRIBUTING.md`.

## [0.1.0] - 2026-10-28

### Added

- Initial benchmark with Velma, Deepgram, AssemblyAI, Whisper via Hugging Face, Moonshine Tiny and Base, Google Chirp 3, MAI-Transcribe 2, and whisper.cpp Tiny and Base. Includes LibriSpeech, VoxPopuli, and Common Voice datasets with word error rate (WER) and mean and median latency metrics.
