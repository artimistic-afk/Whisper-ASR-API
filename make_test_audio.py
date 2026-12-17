import pyttsx3

TEXT = (
    "Welcome to Ripped Lions gym. The monthly standard package costs three "
    "thousand five hundred rupees. Members who join today also pay a "
    "registration fee of two thousand rupees. The gym staff is very well mannered "
    "and will help you with your fitness goals. The gym is open from 6 am to 10 pm every day. "
    "There are two trainers: "
    "one is a general trainer and one is a personal trainer."
)

engine = pyttsx3.init()
engine.save_to_file(TEXT, "test_audio.wav")
engine.runAndWait()
print("Saved test_audio.wav")