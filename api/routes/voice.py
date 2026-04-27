from fastapi import APIRouter, UploadFile, File, Form
from fastapi.responses import FileResponse
from agent.graph import run_agent
from voice.stt import transcribe_audio
from voice.tts import save_audio
import base64
import tempfile
import os

router = APIRouter()


@router.post("/process")
async def process_voice(
    audio: UploadFile = File(...),
    user_id: str = Form(default="default"),
    language: str = Form(default="ar"),
):
    """Full voice pipeline: audio file → STT → agent → TTS → audio response."""
    suffix = os.path.splitext(audio.filename)[1] if audio.filename else ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await audio.read())
        input_path = tmp.name

    try:
        transcript = transcribe_audio(input_path, language=language)
        if not transcript:
            return {"error": "Could not transcribe audio"}

        response_text = run_agent(transcript, session_id=user_id, user_id=user_id)

        output_path = input_path.replace(suffix, "_response.mp3")
        save_audio(response_text, output_path)

        # HTTP headers are ASCII-only — base64-encode Arabic/Unicode text
        return FileResponse(
            output_path,
            media_type="audio/mpeg",
            headers={
                "X-Transcript": base64.b64encode(transcript.encode()).decode(),
                "X-Response":   base64.b64encode(response_text.encode()).decode(),
                "Access-Control-Expose-Headers": "X-Transcript, X-Response",
            },
        )
    finally:
        if os.path.exists(input_path):
            os.unlink(input_path)


@router.post("/transcribe")
async def transcribe_only(
    audio: UploadFile = File(...),
    language: str = Form(default="ar"),
):
    """STT only — returns transcript without running the agent."""
    suffix = os.path.splitext(audio.filename)[1] if audio.filename else ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await audio.read())
        input_path = tmp.name

    try:
        transcript = transcribe_audio(input_path, language=language)
        return {"transcript": transcript, "language": language}
    finally:
        if os.path.exists(input_path):
            os.unlink(input_path)
