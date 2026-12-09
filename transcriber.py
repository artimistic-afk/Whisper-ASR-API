import io
from functools import lru_cache

import numpy as np
import soundfile as sf

from settings import settings

sample_rate = 16000

def load_audio (data : bytes) -> np.ndarray:
    """Turn uploaded file bytes into the mono 16 khz float32 audio Whisper model expects."""
    audio, rate = sf.read (io.BytesIO (data), dtype = "float32", always_2d = True )
    audio = audio.mean (axis = 1)
    if rate != sample_rate:
        new_length = int (len(audio) * sample_rate / rate)
        old_position = np.linspace (0, len(audio) - 1, num = new_length)
        audio = np.interp (old_position, np.arange (len(audio)), audio)
    return audio.astype (np.float32)

@lru_cache
def get_whisper_model ():
    """Load the Whispermodel once, the first time it is needed, then resue it>"""
    import whisper
    return whisper.load_model (settings.whisper_model, device = "cpu")


def transcribe(audio: np.ndarray, language: str | None, word_timestamps: bool) -> dict:
    """Run Whisper on the audio and return its raw result."""
    return get_whisper_model().transcribe(
        audio, fp16=False, language=language, word_timestamps=word_timestamps)