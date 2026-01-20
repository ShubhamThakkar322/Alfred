# voice/audio_utils.py

def clean_text(text: str) -> str:
    """
    Basic cleanup for transcribed text
    """
    return text.replace("\n", " ").strip()
