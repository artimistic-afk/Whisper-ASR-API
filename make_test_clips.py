"""Make two test clips with the same message: one in English, one in Urdu.

Because we know exactly what was said, we can compare Whisper's output
with the original text and measure speed and accuracy for each language.

Run:  python make_test_clips.py
Needs: pip install edge-tts (and internet, it uses Microsoft's online voices)
"""

import asyncio

import edge_tts

ENGLISH = (
    "Assalam o Alaikum, my name is Abdurrahman and I run Ripped Lions Gym in Islamabad. "
    "Our gym has separate timings for men and women. "
    "If you want to live a healthy life, exercise daily, drink more water "
    "and get a full night's sleep. "
    "Our monthly fee is very reasonable, and new members also get "
    "a special discount on registration. "
    "Contact us today for more information."
)

URDU = (
    "السلام علیکم، میرا نام عبدالرحمن ہے اور میں اسلام آباد میں رپڈ لائنز جم چلاتا ہوں۔ "
    "ہمارے جم میں مردوں اور خواتین دونوں کے لیے الگ الگ اوقات ہیں۔ "
    "اگر آپ صحت مند زندگی گزارنا چاہتے ہیں تو روزانہ ورزش کریں، پانی زیادہ پئیں اور رات کو پوری نیند لیں۔ "
    "ہماری ماہانہ فیس بہت مناسب ہے اور نئے ممبران کے لیے رجسٹریشن پر خصوصی رعایت بھی دستیاب ہے۔ "
    "مزید معلومات کے لیے آج ہی ہم سے رابطہ کریں۔"
)

# A list of dicts: one dict per clip, with the file name, the voice and the text
CLIPS = [
    {"file": "english_test.mp3", "voice": "en-US-GuyNeural", "text": ENGLISH},
    {"file": "urdu_test.mp3", "voice": "ur-PK-AsadNeural", "text": URDU},
]


async def main():
    for clip in CLIPS:
        await edge_tts.Communicate(clip["text"], clip["voice"]).save(clip["file"])
        print(f"Saved {clip['file']}  ({clip['voice']})")


if __name__ == "__main__":  # only make the files when this script is run directly
    asyncio.run(main())