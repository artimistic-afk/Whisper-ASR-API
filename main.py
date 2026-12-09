import time

import soundfile as sf
from fastapi import FastAPI, HTTPException, UploadFile

import transcriber
from settings import settings

app = FastAPI(
    title="Whisper ASR API",
    version="0.1.0",
    description="Upload an audio file and get back the text, with timestamps.",
)


@app.get("/health")
def health():
    """Is the API up, and which Whisper model does it use?"""
    return {"status": "ok", "model": settings.whisper_model}


@app.post("/transcribe")
async def transcribe(
    file: UploadFile, language: str | None = None, word_timestamps: bool = False
):
    """Upload WAV, FLAC, OGG or MP3 audio; get the text and timestamped segments."""
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="The file is empty")
    try:
        audio = transcriber.load_audio(data)
    except sf.LibsndfileError:
        raise HTTPException(
            status_code=400,
            detail="Could not read the audio. Use WAV, FLAC, OGG or MP3",
        ) from None

    duration = len(audio) / transcriber.sample_rate
    limit = settings.max_audio_seconds
    if duration > limit:
        raise HTTPException(
            status_code=400, detail=f"Audio is {duration:.0f} s; the limit is {limit} s"
        )

    started = time.perf_counter()
    result = transcriber.transcribe(audio, language, word_timestamps)
    seconds = time.perf_counter() - started

    segments = []
    for s in result["segments"]:
        segment = {
            "start": round(s["start"], 2),
            "end": round(s["end"], 2),
            "text": s["text"].strip(),
        }
        if word_timestamps:
            segment["words"] = [
                {
                    "word": w["word"].strip(),
                    "start": round(w["start"], 2),
                    "end": round(w["end"], 2),
                    "probability": round(w["probability"], 2),
                }
                for w in s.get("words", [])
            ]
        segments.append(segment)

    return {
        "model": settings.whisper_model,
        "language": result.get("language"),
        "audio_seconds": round(duration, 2),
        "processing_seconds": round(seconds, 2),
        "real_time_factor": round(seconds / duration, 3) if duration else None,
        "text": result["text"].strip(),
        "segments": segments,
    }