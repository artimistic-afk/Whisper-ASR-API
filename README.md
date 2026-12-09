# Whisper ASR API

A FastAPI service that transcribes uploaded audio with OpenAI Whisper and returns the
text, the detected language, timestamped segments and, optionally, word-level
timestamps with confidence scores.

Part of the speech-to-text (ASR) task at Rapidev: model comparison in Google Colab,
then serving the chosen model through an API.

## Endpoints

| Method | Path | What it does |
| --- | --- | --- |
| GET | `/health` | Status and the Whisper model in use |
| POST | `/transcribe` | Upload WAV, FLAC, OGG or MP3 (max 10 minutes). Options: `language` (e.g. `en`), `word_timestamps=true` |

Interactive docs: `http://127.0.0.1:8000/docs`

## Run it

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    copy .env.example .env
    uvicorn main:app --reload

Settings in `.env`: `WHISPER_MODEL` (tiny, base, small...) and `MAX_AUDIO_SECONDS`.

## Tests

    pytest

The tests replace Whisper with a fake result (pytest monkeypatch), so they run in under
a second and need no model download.

## Example result (laptop CPU, Whisper base, 9.9 s clip)

| Request | Processing time | Real-time factor |
| --- | --- | --- |
| First (includes loading the model) | 37.4 s | 3.79 |
| Later requests (model cached) | 1.2 s | 0.12 |

Lowest word confidence was on the gym name ("Lions" 0.49), which was also the only
transcription error ("RIP Lions" for "Ripped Lions").

## Model comparison (Colab, 57-second LibriSpeech clip)

| Model | WER | Time |
| --- | --- | --- |
| wav2vec2-base-960h | 2.6% | 0.52 s |
| whisper-small | 2.6% | 4.65 s |
| whisper-base | 5.2% | 6.61 s |
| distil-whisper-small.en | 7.3% | 2.88 s |
| whisper-tiny | 8.4% | 1.90 s |

10-minute file, whisper-small: 65.9 s (RTF 0.109), WER 2.9%.

Findings:
- Bigger Whisper models are more accurate; tiny made about 4x the errors of small.
- Whisper processes audio in 30-second windows, which is why long audio is slow.
- Whisper hallucinates on silence and noise; wav2vec2 returned nothing, which is correct.
- wav2vec2's score is flattered: it was trained on LibriSpeech, the same source as the test audio.
- Timings vary between runs; repeat and take the median for a fair comparison.

## Design
- `transcriber.py`: audio loading (mono, resampled to 16 kHz, no ffmpeg needed) and the
  Whisper model, loaded once and cached.
- `main.py`: the API: input checks (empty, unreadable, too long → 400), timing, response.
- `settings.py`: settings from `.env`.

Full notebook: [notebooks/whisper_asr_comparison.ipynb](notebooks/whisper_asr_comparison.ipynb)