import io
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf

from settings import settings

sample_rate = 16000


class AudioError(Exception):
    """The uploaded file could not be read as audio."""


def load_audio(data: bytes) -> np.ndarray:
    """Turn uploaded file bytes into the mono 16 kHz float32 audio Whisper expects."""

    try:
        audio, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except sf.LibsndfileError:
        return load_with_ffmpeg(data)
    audio = audio.mean(axis=1)
    if rate != sample_rate:
        new_length = int(len(audio) * sample_rate / rate)
        old_position = np.linspace(0, len(audio) - 1, num=new_length)
        audio = np.interp(old_position, np.arange(len(audio)), audio)
    return audio.astype(np.float32)


def load_with_ffmpeg(data: bytes) -> np.ndarray:
    """Decode any audio or video format with ffmpeg, straight to mono 16 kHz float32."""
    import imageio_ffmpeg  # ships its own ffmpeg, so nothing extra to install

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "upload"
        path.write_bytes(data)  # a real file: some formats (M4A, MP4) can't be read from a pipe
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-nostdin",
            "-loglevel", "error",
            "-i", str(path),       # the uploaded file
            "-vn",                 # ignore any video
            "-ac", "1",            # mono
            "-ar", str(sample_rate),  # 16 kHz
            "-f", "f32le",         # raw float32 samples
            "pipe:1",              # write them to stdout instead of a file
        ]
        result = subprocess.run(command, capture_output=True)
    if result.returncode != 0 or not result.stdout:
        raise AudioError("ffmpeg could not read the file")
    return np.frombuffer(result.stdout, dtype=np.float32).copy()


@lru_cache
def get_whisper_model():
    """Load the Whisper model once, the first time it is needed, then reuse it."""
    import whisper

    return whisper.load_model(settings.whisper_model, device="cpu")


def transcribe(audio: np.ndarray, language: str | None, word_timestamps: bool) -> dict:
    """Run Whisper on the audio and return its raw result."""
    return get_whisper_model().transcribe(
        audio, fp16=False, language=language, word_timestamps=word_timestamps
    )