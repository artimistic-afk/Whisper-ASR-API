"""Gradio frontend for the Whisper ASR API.

1. Start the API:      uvicorn main:app --reload
2. Start this page:    python gradio_app.py
3. Open:               http://127.0.0.1:7860

The page doesn't run Whisper itself: it sends the audio to the API's
/transcribe endpoint and shows the JSON it gets back.
"""

import os
from pathlib import Path

import gradio as gr
import requests

API_URL = os.getenv("WHISPER_API_URL", "http://127.0.0.1:8000")

# What the user picks -> the language code the API expects (None = auto-detect)
LANGUAGES = {
    "Detect automatically": None,
    "English": "en",
    "Urdu": "ur",
    "Hindi": "hi",
    "Punjabi": "pa",
    "Arabic": "ar",
}

LOW_CONFIDENCE = 0.5  # words below this are highlighted


def check_api() -> str:
    """Shown at the top of the page: is the API running, and which model does it use?"""
    try:
        health = requests.get(f"{API_URL}/health", timeout=3).json()
        return f"🟢 Connected to the API at `{API_URL}` · model: **{health['model']}**"
    except requests.RequestException:
        return f"🔴 Can't reach the API at `{API_URL}`. Start it with `uvicorn main:app --reload`."


def transcribe(
    audio_path: str | None, language_name: str, word_timestamps: bool, history: list
):
    """Send the audio to the API and turn its JSON answer into the page's outputs.

    history: the rows of the "Run history" table so far (kept by Gradio for this browser tab).
    """
    if audio_path is None:
        raise gr.Error("Upload or record some audio first.")

    params = {"word_timestamps": word_timestamps}
    language = LANGUAGES[language_name]
    if language:
        params["language"] = language

    try:
        with open(audio_path, "rb") as audio_file:
            response = requests.post(
                f"{API_URL}/transcribe",
                params=params,
                files={"file": (Path(audio_path).name, audio_file)},
                timeout=900,  # long audio on CPU can take a while
            )
    except requests.ConnectionError:
        raise gr.Error(f"Can't reach the API at {API_URL}. Is uvicorn running?") from None

    if response.status_code != 200:
        try:
            detail = response.json()["detail"]
        except (ValueError, KeyError):
            detail = response.text
        raise gr.Error(f"The API answered {response.status_code}: {detail}")

    result = response.json()

    summary = (
        f"**Language:** {result['language']}  ·  "
        f"**Audio:** {result['audio_seconds']} s  ·  "
        f"**Model load:** {result['model_load_seconds']} s  ·  "
        f"**Transcription:** {result['processing_seconds']} s  ·  "
        f"**Real-time factor:** {result['real_time_factor']}  ·  "
        f"**Model:** {result['model']}"
    )

    segments = [[s["start"], s["end"], s["text"]] for s in result["segments"]]

    words = []      # rows for the words table
    confidence = []  # (word, label) pairs for the highlighted text
    for segment in result["segments"]:
        for w in segment.get("words", []):
            words.append([w["word"], w["start"], w["end"], w["probability"]])
            label = "low confidence" if w["probability"] < LOW_CONFIDENCE else None
            confidence.append((w["word"] + " ", label))

    # One new row per run: the first run includes loading the model, later runs don't
    history = history + [
        [
            len(history) + 1,
            Path(audio_path).name,
            result["language"],
            result["audio_seconds"],
            result["model_load_seconds"],
            result["processing_seconds"],
            result["total_seconds"],
            result["real_time_factor"],
        ]
    ]

    return result["text"], summary, segments, confidence, words, result, history, history


with gr.Blocks(title="Whisper Speech-to-Text", analytics_enabled=False) as demo:
    gr.Markdown("# 🎙️ Whisper Speech-to-Text\nUpload or record audio and get the text with timestamps.")
    api_status = gr.Markdown()

    with gr.Row():
        with gr.Column(scale=1):
            audio = gr.Audio(
                sources=["upload", "microphone"],
                type="filepath",  # pass the original file to the API, unchanged
                label="Audio (any format, or record from the microphone)",
            )
            language = gr.Dropdown(list(LANGUAGES), value="Detect automatically", label="Language")
            word_timestamps = gr.Checkbox(label="Word timestamps and confidence", value=True)
            button = gr.Button("Transcribe", variant="primary")

        with gr.Column(scale=2):
            text = gr.Textbox(label="Transcript", lines=6)
            summary = gr.Markdown()

    history_state = gr.State([])  # the run history, remembered for this browser tab

    with gr.Tab("Run history"):
        gr.Markdown(
            "Each run is added here. The **first** run includes loading the model; "
            "after that the model stays in memory, so **Model load** is about 0 s."
        )
        history_table = gr.Dataframe(
            headers=[
                "Run", "File", "Language", "Audio (s)",
                "Model load (s)", "Transcription (s)", "Total (s)", "RTF",
            ],
            datatype=["number", "str", "str", "number", "number", "number", "number", "number"],
        )
        clear_button = gr.Button("Clear history", size="sm")
    with gr.Tab("Segments"):
        segments_table = gr.Dataframe(
            headers=["Start (s)", "End (s)", "Text"], datatype=["number", "number", "str"]
        )
    with gr.Tab("Word confidence"):
        gr.Markdown(f"Words with confidence below {LOW_CONFIDENCE} are highlighted.")
        highlighted = gr.HighlightedText(
            label="Words", color_map={"low confidence": "red"}, show_legend=True
        )
        words_table = gr.Dataframe(
            headers=["Word", "Start (s)", "End (s)", "Confidence"],
            datatype=["str", "number", "number", "number"],
        )
    with gr.Tab("Raw JSON"):
        raw_json = gr.JSON(label="The API's full answer")

    button.click(
        transcribe,
        inputs=[audio, language, word_timestamps, history_state],
        outputs=[
            text, summary, segments_table, highlighted, words_table, raw_json,
            history_state, history_table,
        ],
    )
    clear_button.click(lambda: ([], []), outputs=[history_state, history_table])
    demo.load(check_api, outputs=api_status)


if __name__ == "__main__":
    demo.launch()
