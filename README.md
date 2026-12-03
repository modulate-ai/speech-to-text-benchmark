<p align="center">
  <img src="assets/banner.png" alt="Speech-to-Text Benchmark" width="100%">
</p>

# Speech-to-Text Benchmark

A reproducible comparison of nine speech-to-text engines on the same audio with the same scoring: [Velma Transcribe](https://www.modulate.ai/api/speech-to-text), Deepgram, AssemblyAI, Google Chirp 3 and Microsoft MAI-Transcribe 2 (hosted), and Moonshine and whisper.cpp (local). The layout follows [Picovoice's speech-to-text-benchmark](https://github.com/Picovoice/speech-to-text-benchmark): one CLI, one file per engine, shared scoring, and results and plots checked into the repo.

> The samples are small (20 files and 163 to 482 reference words per dataset), so a difference of one or two words moves WER by about 0.2 to 0.6 points. Read the numbers as indicative, not as a ranking.

## Table of contents

- [Data](#data)
- [Metrics](#metrics)
- [Engines and models](#engines-and-models)
- [Usage](#usage)
- [Results](#results)
- [Text normalisation](#text-normalisation)
- [Repository layout](#repository-layout)
- [Changelog](CHANGELOG.md)
- [Limitations](#limitations)

## Data

20 English files per dataset. Audio is downloaded on demand into `datasets/audio/` and is not committed. The files used are listed in `datasets/manifests/<dataset>.json`.

| Dataset | Source | Slice | Audio | Reference words |
|---|---|---|---|---|
| LibriSpeech | `openslr/librispeech_asr`, `clean`, `test` | first 20 | 164 s | 441 |
| VoxPopuli | `facebook/voxpopuli`, `en`, `test` | first 20 | 183 s | 482 |
| Common Voice | `fixie-ai/common_voice_17_0`, `en`, `test` (parquet mirror of Common Voice 17) | first 20 | 108 s | 163 |

## Metrics

| Metric | Definition |
|---|---|
| WER | Word error rate with [`jiwer`](https://github.com/jitsi/jiwer) over the whole slice, after [normalisation](#text-normalisation). |
| Latency | Wall-clock seconds per file, reported as the mean and median over files. Hosted APIs include upload and server time. Local engines run on the test machine with no network. AssemblyAI is timed from the start of the upload to the finished transcript. |
| USD per audio hour | The vendor's published batch price for the model used. |

Velma, Deepgram and AssemblyAI are called 3 times per file and the latencies averaged. Chirp 3 and MAI-Transcribe 2 are called 2 times per file. Modulate's own account of how it benchmarks speech models is in its [benchmark methodology](https://www.modulate.ai/benchmark-methodology?utm_source=github&utm_medium=repo&utm_campaign=infrasity_m1_repo1).

## Engines and models

| Engine | File | Model | Settings | USD per audio hour |
|---|---|---|---|---|
| Velma Transcribe | `engines/velma.py` | `velma-2-stt-batch-english-vfast` | none | 0.025 ([pricing](https://www.modulate.ai/api-pricing?utm_source=github&utm_medium=repo&utm_campaign=infrasity_m1_repo1)) |
| Deepgram | `engines/deepgram.py` | `nova-3` | `language=en`, `smart_format=true` | 0.258 ([pricing](https://deepgram.com/pricing)) |
| AssemblyAI | `engines/assemblyai.py` | `universal-3-5-pro` | `language_code=en` | 0.21 ([pricing](https://www.assemblyai.com/pricing)) |
| Google Chirp 3 | `engines/openrouter_stt.py` | `google/chirp-3` via OpenRouter | `language=en` | 0.961 ([pricing](https://openrouter.ai/google/chirp-3)) |
| MAI-Transcribe 2 | `engines/openrouter_stt.py` | `microsoft/mai-transcribe-2` via OpenRouter | `language=en` | 0.10 ([pricing](https://openrouter.ai/microsoft/mai-transcribe-2)) |
| Whisper large-v3 (HF) | `engines/whisper_hf.py` | `openai/whisper-large-v3` via Hugging Face (DeepInfra) | none | 0.027 ([pricing](https://deepinfra.com/openai/whisper-large-v3)) |
| Moonshine Tiny | `engines/moonshine_local.py` | `moonshine-ai/moonshine-tiny`, local | Transformers, CPU | 0 |
| Moonshine Base | `engines/moonshine_local.py` | `moonshine-ai/moonshine-base`, local | Transformers, CPU | 0 |
| whisper.cpp tiny.en | `engines/whisper_cpp_local.py` | `ggml-tiny.en.bin`, local | `whisper-server`, Metal | 0 |
| whisper.cpp base.en | `engines/whisper_cpp_local.py` | `ggml-base.en.bin`, local | `whisper-server`, Metal | 0 |
| Oruk Fourier 2B (hosted) | `engines/oruk_fourier_2b.py` | `oruk-fourier-2b` via Oruk API | `language=en` | 0.48 ([pricing](https://oruk.ai/pricing)) |
| Oruk Fourier 2B (local) | `engines/oruk_fourier_2b.py` | `oruk/oruk-fourier-2b`, local ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)) | Transformers >= 5.21, `language=en` | 0 |

Hosted prices are pay-as-you-go batch rates from the vendors' pricing pages (October 2026). Local engines have no API charge; local compute is not counted.

API references: [Velma](https://docs.modulate.ai/api-reference/stt/batch-english-vfast?utm_source=github&utm_medium=repo&utm_campaign=infrasity_m1_repo1), [Deepgram](https://developers.deepgram.com/docs/pre-recorded-audio), [AssemblyAI](https://www.assemblyai.com/docs/getting-started/transcribe-an-audio-file), [OpenRouter](https://openrouter.ai/docs/guides/overview/multimodal/stt), [Hugging Face](https://huggingface.co/docs/inference-providers/tasks/automatic-speech-recognition).

## Usage

```bash
git clone [https://github.com/modulate-ai/speech-to-text-benchmark](https://github.com/modulate-ai/speech-to-text-benchmark) && cd speech-to-text-benchmark
python3.11 -m venv .venv && source .venv/bin/activate   # Python 3.10 or newer
pip install -r requirements.txt
cp .env.example .env     # set VELMA_API_KEY, DEEPGRAM_API_KEY, ASSEMBLYAI_API_KEY, OPENROUTER_API_KEY, HF_TOKEN
