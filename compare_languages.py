"""Fair English vs Urdu test: the same message, the same voice service, the same model.

1. Run make_test_clips.py first (it makes english_test.mp3 and urdu_test.mp3).
2. Then run:  python compare_languages.py

The model is loaded once before timing, and each clip is transcribed 3 times,
so the numbers show the model's real speed (no loading time mixed in).
"""

import time
import unicodedata

import transcriber
from make_test_clips import ENGLISH, URDU

RUNS = 3

TESTS = [
    {"name": "English", "file": "english_test.mp3", "language": "en", "text": ENGLISH},
    {"name": "Urdu", "file": "urdu_test.mp3", "language": "ur", "text": URDU},
]


def words(text: str) -> list[str]:
    """Lowercase words without punctuation, so only real word differences count."""
    # punctuation (category "P...", e.g. . , ، ۔) becomes a space; Urdu marks like ُ stay
    cleaned = "".join(" " if unicodedata.category(c).startswith("P") else c for c in text)
    return cleaned.lower().split()


def word_error_rate(reference: str, hypothesis: str) -> float:
    """(substitutions + deletions + insertions) / number of words in the reference."""
    ref, hyp = words(reference), words(hypothesis)
    row = list(range(len(hyp) + 1))  # edit distance, one row at a time
    for i, ref_word in enumerate(ref, start=1):
        previous, row[0] = row[0], i
        for j, hyp_word in enumerate(hyp, start=1):
            previous, row[j] = row[j], min(
                row[j] + 1,  # a word was deleted
                row[j - 1] + 1,  # a word was inserted
                previous + (ref_word != hyp_word),  # same word, or substituted
            )
    return row[-1] / len(ref)


def main():
    print("Loading the model (not timed)...")
    transcriber.get_whisper_model()

    results = []
    for test in TESTS:
        with open(test["file"], "rb") as f:
            audio = transcriber.load_audio(f.read())
        seconds_of_audio = len(audio) / transcriber.sample_rate

        times = []
        for run in range(RUNS):
            started = time.perf_counter()
            result = transcriber.transcribe(audio, test["language"], word_timestamps=False)
            times.append(time.perf_counter() - started)
            print(f"  {test['name']} run {run + 1}: {times[-1]:.2f} s")

        average = sum(times) / RUNS
        tokens = sum(len(segment["tokens"]) for segment in result["segments"])
        results.append(
            {
                "name": test["name"],
                "audio": seconds_of_audio,
                "average": average,
                "rtf": average / seconds_of_audio,
                "tokens": tokens,
                "tokens_per_second": tokens / average,
                "wer": word_error_rate(test["text"], result["text"]),
                "text": result["text"].strip(),
            }
        )

    print()
    print(f"{'':8} {'audio s':>8} {'avg s':>7} {'RTF':>6} {'tokens':>7} {'tok/s':>6} {'WER':>6}")
    for r in results:
        print(
            f"{r['name']:8} {r['audio']:8.2f} {r['average']:7.2f} {r['rtf']:6.3f} "
            f"{r['tokens']:7d} {r['tokens_per_second']:6.1f} {r['wer']:6.0%}"
        )
    print()
    for r in results:
        print(f"{r['name']} text: {r['text']}")


if __name__ == "__main__":
    main()