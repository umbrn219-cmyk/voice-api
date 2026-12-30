import asyncio
import hmac
import os

import edge_tts
from fastapi import FastAPI, File, Form, Header, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from groq import Groq
from pydantic import BaseModel

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

APP_API_KEY = os.environ.get("APP_API_KEY", "")
groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"), timeout=18.0, max_retries=0)
VERSION = "2026-12-30.2"
MIXED_CONTEXT = (
    "हिंदी और English की बातचीत। हिंदी शब्द देवनागरी में, English words "
    "and application names in English. Hinglish."
)


def verify_key(x_api_key):
    if not APP_API_KEY:
        raise HTTPException(status_code=503, detail="Voice service is not configured")
    if not x_api_key or not hmac.compare_digest(x_api_key.encode(), APP_API_KEY.encode()):
        raise HTTPException(status_code=401, detail="Invalid API key")


# Give the recognizer script and spelling context only. No user history,
# addresses, sample commands or per-request vocabulary go into this hint.
DESKTOP_CONTEXT = (
    "कंप्यूटर की भाषा हिन्दी और English है। "
    "Desktop, Settings, Notepad, Calculator, Calendar, Chrome, Paint, "
    "File Explorer, browser, window, file, folder, document, screenshot, "
    "Downloads, task, reminder, email. "
    "बताइए, दीजिए, पढ़, दिखाइए, बना, रोक, लिख, खोल, कीजिए, बंद, मत, नहीं।"
)


def speech_options(language):
    if language == "auto":
        return {}
    if language in ("hi", "en"):
        return {"language": language}
    if language == "hinglish":
        return {"language": "hi", "prompt": MIXED_CONTEXT}
    if language == "multilingual":
        return {"prompt": MIXED_CONTEXT}
    if language in ("desktop", "desktop-hi"):
        options = {"prompt": DESKTOP_CONTEXT}
        if language == "desktop-hi":
            options["language"] = "hi"
        return options
    raise HTTPException(status_code=422, detail="Unsupported language")


def provider_error(exc):
    if getattr(exc, "status_code", None) == 429:
        response = getattr(exc, "response", None)
        retry = getattr(response, "headers", {}).get("retry-after", "")
        headers = {"Retry-After": retry} if retry.isascii() and retry.isdigit() else {}
        return HTTPException(status_code=429, detail="Voice service busy", headers=headers)
    if isinstance(exc, TimeoutError) or type(exc).__name__ == "APITimeoutError":
        return HTTPException(status_code=504, detail="Voice service timed out")
    return HTTPException(status_code=502, detail="Voice service unavailable")


class TTSRequest(BaseModel):
    text: str
    voice: str = "en-IN-NeerjaNeural"


@app.get("/")
def home():
    return {"status": "Voice API is running", "version": VERSION}


@app.post("/stt")
async def speech_to_text(
    response: Response,
    file: UploadFile = File(...),
    x_api_key: str = Header(None),
    language: str = Form("auto"),
):
    verify_key(x_api_key)
    options = speech_options(language)
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=422, detail="Missing audio")
    try:
        result = await asyncio.to_thread(
            groq_client.audio.transcriptions.create,
            file=(file.filename or "audio.m4a", audio_bytes),
            model="whisper-large-v3-turbo",
            **options,
        )
    except Exception as exc:
        raise provider_error(exc) from None
    response.headers["X-Voice-Version"] = VERSION
    response.headers["X-Voice-Language"] = language
    return {"text": result.text}


@app.post("/tts")
async def text_to_speech(req: TTSRequest, x_api_key: str = Header(None)):
    verify_key(x_api_key)

    async def audio_stream():
        communicate = edge_tts.Communicate(req.text, req.voice)
        async for chunk in communicate.stream():
            if chunk["type"] == "audio" and chunk["data"]:
                yield chunk["data"]

    # Fail before sending HTTP 200 if synthesis returns no audio.
    stream = audio_stream()
    try:
        first = await asyncio.wait_for(stream.__anext__(), timeout=18.0)
    except Exception as exc:
        await stream.aclose()
        raise provider_error(exc) from None

    async def playback():
        try:
            yield first
            async for data in stream:
                yield data
        finally:
            await stream.aclose()

    return StreamingResponse(playback(), media_type="audio/mpeg",
                             headers={"X-Voice-Version": VERSION})
