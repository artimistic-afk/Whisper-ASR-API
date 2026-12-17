Whisper ASR API

A FastAPI service that transcribes uploaded audio with OpenAI Whisper and returns the text, the detected language, timestamped segments and, optionally, word-level timestamps with confidence scores.

Part of the speech-to-text (ASR) task at Rapidev: model comparison in Google Colab, then serving the chosen model through an API.

Endpoints
Method	Path	What it does
GET	/health	Status and the Whisper model in use
POST	/transcribe	Upload any audio or video file (max 10 minutes). Options: language (e.g. en), word_timestamps=true

Interactive docs: http://127.0.0.1:8000/docs

Run it
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
uvicorn main:app --reload

Settings in .env: WHISPER_MODEL (tiny, base, small...) and MAX_AUDIO_SECONDS.

Web page (Gradio)

With the API running, start the page in a second terminal:

python gradio_app.py

Open http://127.0.0.1:7860. Upload any audio file or record from the microphone, choose the language (or detect it), and see the transcript, timing, segments, word confidence (low-confidence words highlighted) and the raw JSON. The Run history tab lists every run with the model loading time and the transcription time separately: the first run includes loading the model, later runs reuse it from memory. The page calls the API's /transcribe endpoint; set WHISPER_API_URL if the API runs elsewhere.

Tests
pytest

The tests replace Whisper with a fake result (pytest monkeypatch), so they run in under a second and need no model download.

Example result (laptop CPU, Whisper base, 9.9 s clip)
Request	Processing time	Real-time factor
First (includes loading the model)	37.4 s	3.79
Later requests (model cached)	1.2 s	0.12

Lowest word confidence was on the gym name ("Lions" 0.49), which was also the only transcription error ("RIP Lions" for "Ripped Lions").

Model comparison (Colab, 57-second LibriSpeech clip)
Model	WER	Time
wav2vec2-base-960h	2.6%	0.52 s
whisper-small	2.6%	4.65 s
whisper-base	5.2%	6.61 s
distil-whisper-small.en	7.3%	2.88 s
whisper-tiny	8.4%	1.90 s

10-minute file, whisper-small: 65.9 s (RTF 0.109), WER 2.9%.

Findings:

Bigger Whisper models are more accurate; tiny made about 4x the errors of small.
Whisper processes audio in 30-second windows, which is why long audio is slow.
Whisper hallucinates on silence and noise; wav2vec2 returned nothing, which is correct.
wav2vec2's score is flattered: it was trained on LibriSpeech, the same source as the test audio.
Timings vary between runs; repeat and take the median for a fair comparison.
Design
transcriber.py: audio loading (mono, resampled to 16 kHz) and the Whisper model, loaded once and cached. WAV, FLAC, OGG and MP3 are read with soundfile; any other format (M4A, AAC, OPUS, WebM, video) is converted with the ffmpeg bundled in imageio-ffmpeg.
main.py: the API: input checks (empty, unreadable, too long → 400), timing, response.
settings.py: settings from .env.
gradio_app.py: the web page; it sends the audio to the API and shows the result.
The response reports model_load_seconds (about 0 after the first request, thanks to lru_cache), processing_seconds (Whisper only, used for the RTF) and total_seconds.
main.py runs audio loading and Whisper in a worker thread (run_in_threadpool), so the API keeps answering other requests while a transcription is running. Segment and word end times are capped at the audio length (Whisper pads audio to 30 s, so the last end time could otherwise fall past the end).

Full notebook: notebooks/Whisper_ASR_Comparison_.ipynb

English vs Urdu (Whisper base, CPU)

Same message in both languages, same text-to-speech service (make_test_clips.py), model loaded before timing, 3 runs averaged (compare_languages.py):

Language	Audio	RTF	Tokens	Tokens/s	WER
English	24.2 s	0.080	90	46.5	9%
Urdu	29.3 s	0.141	220	53.2	41%

Urdu is slower because Whisper's tokenizer splits Urdu into about 2.4x more tokens, and the decoder writes one token per step at about the same speed for both. Accuracy is lower because Urdu had far less training data.

Helper scripts
Script	What it does
make_test_audio.py	English test clip with the offline Windows voice (pyttsx3)
make_test_clips.py	The same message in English and Urdu (edge-tts, needs internet)
compare_languages.py	English vs Urdu benchmark: RTF, tokens, word error rate
experiments/inspect_model.py	Prints the model class, dimensions and parameter count
experiments/cache_test.py	Shows how @lru_cache runs a function body only once