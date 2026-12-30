import os
from fastapi import FastAPI, UploadFile, File, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from groq import Groq
import edge_tts

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
APP_API_KEY = os.environ.get("APP_API_KEY", "my-secret-key")
groq_client = Groq(api_key=GROQ_API_KEY)

def verify_key(x_api_key: str = Header(None)):
    if x_api_key != APP_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")

class TTSRequest(BaseModel):
    text: str
    voice: str = "en-IN-NeerjaNeural"

@app.get("/")
def home():
    return {"status": "Voice API is running"}

@app.post("/stt")
async def speech_to_text(
    file: UploadFile = File(...),
    x_api_key: str = Header(None)
):
    verify_key(x_api_key)
    audio_bytes = await file.read()
    transcription = groq_client.audio.transcriptions.create(
        file=(file.filename or "audio.m4a", audio_bytes),
        model="whisper-large-v3-turbo"
    )
    return {"text": transcription.text}

@app.post("/tts")
async def text_to_speech(
    req: TTSRequest,
    x_api_key: str = Header(None)
):
    verify_key(x_api_key)
    async def audio_stream():
        communicate = edge_tts.Communicate(req.text, req.voice)
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                yield chunk["data"]
    return StreamingResponse(audio_stream(), media_type="audio/mpeg")
