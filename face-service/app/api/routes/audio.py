from fastapi import APIRouter, UploadFile, File, Form
import json
from app.controllers.audio_controller import speech_to_text

router = APIRouter()

@router.post("/speech-to-text")
async def stt(audio: UploadFile = File(...), conversation: str = Form(None)):
    old_conversation = []
    if conversation :
        old_conversation = json.loads(conversation)
    return await speech_to_text(audio, old_conversation)