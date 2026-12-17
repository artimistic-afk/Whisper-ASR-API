import time

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

import transcriber
from settings import settings

app = FastAPI(
    title="Whisper ASR API",
    version="0.1.0",
    description="Upload an audio or video file and get back the text, with timestamps.",
)


@app.get("/health")
def health():
    """Is the API up, and which Whisper model does it use?"""
    return {"status": "ok", "model": settings.whisper_model}


@app.post("/transcribe")
async def transcribe(
    file: UploadFile, language: str | None = None, word_timestamps: bool = False
):
    """Upload any audio (or video) file; get the text and timestamped segments."""
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="The file is empty")
    try:
        # CPU-heavy work runs in a worker thread, so the server can still answer
        # other requests (like /health from the web page) while it works
        audio = await run_in_threadpool(transcriber.load_audio, data)
    except transcriber.AudioError:
        raise HTTPException(
            status_code=400, detail="Could not read the file as audio"
        ) from None

    duration = len(audio) / transcriber.sample_rate
    limit = settings.max_audio_seconds
    if duration > limit:
        raise HTTPException(
            status_code=400, detail=f"Audio is {duration:.0f} s; the limit is {limit} s"
        )

    # Time the model loading on its own: slow on the first request, about 0 s after that
    # (lru_cache returns the model that is already in memory)
    load_started = time.perf_counter()
    await run_in_threadpool(transcriber.get_whisper_model)
    load_seconds = time.perf_counter() - load_started

    started = time.perf_counter()
    result = await run_in_threadpool(transcriber.transcribe, audio, language, word_timestamps)
    seconds = time.perf_counter() - started

    segments = []
    for s in result["segments"]:
        segment = {
            "start": round(s["start"], 2),
            # Whisper pads audio to 30 s, so the last end time can fall past the real end
            "end": round(min(s["end"], duration), 2),
            "text": s["text"].strip(),
        }
        if word_timestamps:
            segment["words"] = [
                {
                    "word": w["word"].strip(),
                    "start": round(w["start"], 2),
                    "end": round(min(w["end"], duration), 2),
                    "probability": round(w["probability"], 2),
                }
                for w in s.get("words", [])
            ]
        segments.append(segment)

    return {
        "model": settings.whisper_model,
        "language": result.get("language"),
        "audio_seconds": round(duration, 2),
        "model_load_seconds": round(load_seconds, 2),
        "processing_seconds": round(seconds, 2),
        "total_seconds": round(load_seconds + seconds, 2),
        "real_time_factor": round(seconds / duration, 3) if duration else None,
        "text": result["text"].strip(),
        "segments": segments,
    }