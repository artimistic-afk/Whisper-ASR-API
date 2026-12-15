"""Make an Urdu test clip from text (text-to-speech), to test the Whisper API."""

import asyncio

import edge_tts

TEXT = (
    "السلام علیکم، میرا نام عبدالرحمن ہے اور میں اسلام آباد میں رپڈ لائنز جم چلاتا ہوں۔ "
    "ہمارے جم میں مردوں اور خواتین دونوں کے لیے الگ الگ اوقات ہیں۔ "
    "اگر آپ صحت مند زندگی گزارنا چاہتے ہیں تو روزانہ ورزش کریں، پانی زیادہ پئیں اور رات کو پوری نیند لیں۔ "
    "ہماری ماہانہ فیس بہت مناسب ہے اور نئے ممبران کے لیے رجسٹریشن پر خصوصی رعایت بھی دستیاب ہے۔ "
    "مزید معلومات کے لیے آج ہی ہم سے رابطہ کریں۔"
)
VOICE = "ur-PK-AsadNeural"  # or "ur-PK-UzmaNeural" for a female voice
OUTPUT = "urdu_test.mp3"


async def main():
    await edge_tts.Communicate(TEXT, VOICE).save(OUTPUT)
    print(f"Saved {OUTPUT}")


asyncio.run(main())