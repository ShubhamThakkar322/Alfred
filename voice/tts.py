# voice/tts.py

import pyttsx3
import pyttsx3

engine = pyttsx3.init()
engine.setProperty("rate", 170)

def speak(text: str):
    engine.say(text)
    engine.runAndWait()

engine = pyttsx3.init()
engine.setProperty("rate", 170)

def speak(text: str):
    """
    Converts text to speech
    """
    engine.say(text)
    engine.runAndWait()
