import os
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from agent_config import get_agent_for_user
from dotenv import load_dotenv
import whisper
import tempfile
import sounddevice as sd
import scipy.io.wavfile as wav
import numpy as np

model = whisper.load_model("base")

def record_audio(duration=5, sample_rate=16000):
    recording = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype=np.int16
    )
    sd.wait()

    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    wav.write(temp_file.name, sample_rate, recording)
    return temp_file.name

def speech_to_text(duration=5):
    audio_path = record_audio(duration)
    result = model.transcribe(audio_path)
    return result.get("text", "").strip()

load_dotenv()

API_KEY = os.getenv("INTERNAL_API_KEY")

app = FastAPI(title="AgentBotV2 API")

class ChatRequest(BaseModel):
    user_id: str
    message: str

class ChatResponse(BaseModel):
    response: str

def verify_api_key(x_api_key: str = Header(...)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")
# voice/stt.py

import whisper
import tempfile
import sounddevice as sd
import scipy.io.wavfile as wav
import numpy as np

# Load model once (VERY important for performance)
model = whisper.load_model("base")

def record_audio(duration=5, sample_rate=16000):
    """
    Records audio from microphone and returns path to temp WAV file
    """
    recording = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype=np.int16
    )
    sd.wait()

    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    wav.write(temp_file.name, sample_rate, recording)

    return temp_file.name


def speech_to_text(duration=5):
    """
    Records voice and converts it to text using Whisper
    """
    audio_path = record_audio(duration)

    result = model.transcribe(audio_path)
    text = result.get("text", "").strip()

    return text

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, x_api_key: str = Header(...)):
    verify_api_key(x_api_key)

    agent = get_agent_for_user(req.user_id)
    result = agent.invoke({"input": req.message})

    return {"response": result["output"]}



# ---------- Run ----------
# pip install fastapi uvicorn
# uvicorn api:app --reload


# TO run:
# //pip install fastapi uvicorn
# uvicorn api:app --reload

# TO test:
# POST http://localhost:8000/chat
# {
#   "message": "Schedule a meeting tomorrow at 2pm"
# }
# Test from laptop
# POST /chat
# {
#   "user_id": "laptop",
#   "message": "Remember that my studio is in Surat"
# }
# Test from phone
# POST /chat
# {
#   "user_id": "phone",
#   "message": "Where is my studio?"
# }

# Request body
# {
#   "user_id": "laptop",
#   "message": "Schedule a meeting tomorrow"
# }