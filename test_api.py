import io

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

import transcriber
from main import app

client = TestClient(app)

FAKE_RESULT = {
    "language": "en",
    "text": " Hello from Ripped Lions.",
    "segments": [
        {
            "start": 0.0,
            "end": 1.5,
            "text": " Hello from Ripped Lions.",
            "words": [{"word": " Hello", "start": 0.0, "end": 0.4, "probability": 0.98}],
        }
    ],
}


def make_wav(seconds: float, rate: int = 16000) -> bytes:
    """A short silent WAV file, made in memory."""
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(int(seconds * rate), dtype="float32"), rate, format="WAV")
    return buffer.getvalue()


@pytest.fixture(autouse=True)
def fake_whisper(monkeypatch):
    """Replace the real model with a fake answer, so tests are fast and offline."""
    monkeypatch.setattr(
        transcriber, "transcribe", lambda audio, lang, words: FAKE_RESULT
    )
    monkeypatch.setattr(transcriber, "get_whisper_model", lambda: "fake model")


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_transcribe_returns_text_and_segments():
    files = {"file": ("clip.wav", make_wav(2), "audio/wav")}
    body = client.post("/transcribe", files=files).json()
    assert body["text"] == "Hello from Ripped Lions."
    assert body["audio_seconds"] == 2.0
    assert body["segments"][0]["end"] == 1.5
    assert "words" not in body["segments"][0]


def test_word_timestamps_are_optional():
    files = {"file": ("clip.wav", make_wav(2), "audio/wav")}
    response = client.post("/transcribe", params={"word_timestamps": True}, files=files)
    assert response.json()["segments"][0]["words"][0]["word"] == "Hello"


def test_audio_is_resampled_to_16khz():
    audio = transcriber.load_audio(make_wav(1, rate=44100))
    assert len(audio) == 16000


def test_empty_file_is_rejected():
    files = {"file": ("clip.wav", b"", "audio/wav")}
    assert client.post("/transcribe", files=files).status_code == 400


def test_non_audio_file_is_rejected():
    files = {"file": ("notes.txt", b"this is not audio", "text/plain")}
    assert client.post("/transcribe", files=files).status_code == 400


def test_other_formats_are_converted_with_ffmpeg(tmp_path):
    """M4A (AAC), a typical phone recording, is read through the ffmpeg fallback."""
    import subprocess

    import imageio_ffmpeg

    wav = tmp_path / "clip.wav"
    m4a = tmp_path / "clip.m4a"
    wav.write_bytes(make_wav(1, rate=44100))
    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-i", str(wav), str(m4a)],
        check=True,
    )
    audio = transcriber.load_audio(m4a.read_bytes())
    assert abs(len(audio) - 16000) < 1000  # about 1 second at 16 kHz (AAC adds a little padding)


def test_end_times_never_pass_the_audio_length():
    """The fake segment ends at 1.5 s; with 1 second of audio it must be cut to 1.0."""
    files = {"file": ("clip.wav", make_wav(1), "audio/wav")}
    body = client.post("/transcribe", params={"word_timestamps": True}, files=files).json()
    assert body["segments"][0]["end"] == 1.0
    assert body["segments"][0]["words"][0]["end"] <= 1.0


def test_model_loading_is_timed_separately():
    """The answer splits the time into model loading and transcription."""
    files = {"file": ("clip.wav", make_wav(1), "audio/wav")}
    body = client.post("/transcribe", files=files).json()
    assert body["model_load_seconds"] >= 0
    parts = body["model_load_seconds"] + body["processing_seconds"]
    assert abs(body["total_seconds"] - parts) <= 0.011  # allow for rounding
