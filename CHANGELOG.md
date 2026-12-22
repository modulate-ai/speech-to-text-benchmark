# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- The per-call cache is keyed by engine, model, dataset, file and repeat, so `--model ENGINE=MODEL` no longer returns another model's cached transcripts. Cached failures are retried on resume. Cache lines written before this change carry no model and are not reused.

## [0.1.0] - 2026-10-28

### Added

- Initial benchmark with Velma, Deepgram, AssemblyAI, Whisper via Hugging Face, Moonshine Tiny and Base, Google Chirp 3, MAI-Transcribe 2, and whisper.cpp Tiny and Base. Includes LibriSpeech, VoxPopuli, and Common Voice datasets with word error rate (WER) and mean and median latency metrics.
