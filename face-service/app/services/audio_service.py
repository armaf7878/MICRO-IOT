from app.services.model import whisper_model, openAI_init, tts
from fastapi import UploadFile
import shutil
import tempfile
import os
import torch
import wave
import base64
from datetime import datetime

def speech_to_text_service(audio: UploadFile, old_conversation:list):
    suffix = os.path.splitext(audio.filename)[1] or ".wav"

    os.makedirs("debug_audio", exist_ok=True)

    debug_path = f"debug_audio/record_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"

    with open(debug_path, "wb") as f:
        shutil.copyfileobj(audio.file, f)

    print("Saved debug audio to:", debug_path)

    try:
        print("debug -1")
        segments, info = whisper_model.transcribe(debug_path, language="vi", vad_filter=True)
        print("debug 0")
        text = " ".join([seg.text for seg in segments])
        if(text == ""):
            raise ValueError("No Voice Detect")
        old_conversation.append({
            "role": "user",
            "content": text
        })    

        print("debug 1")
        response =  openAI_init.responses.create(
            prompt={
                    "id": "pmpt_6978b546d3088196a4c6af55035bfcd90dc838f3d07ac89e",
                    "version": "5"
            },
            input=old_conversation
        )
        print(response.output_text)
        if(response.output_text == "Guard Active"):
            return {
                "guard_mode_active": True
            }
        print("Allocated:", torch.cuda.memory_allocated()/1024**2)
        print("Reserved:", torch.cuda.memory_reserved()/1024**2)
       
        audio = tts.infer(text=response.output_text)   
        tts.save(audio, f"debug_audio/response_audio/{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav")
        print(" Saved synthesis to:", f"debug_audio/response_audio/{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav")
        with wave.open(f"debug_audio/response_audio/{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav", 'rb') as wf:
            # Lấy thông số WAV
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()

            # Đọc tất cả frames (PCM raw)
            frames = wf.readframes(n_frames)

            # Encode PCM thành Base64
            pcm_b64 = base64.b64encode(frames).decode('utf-8')
        
        torch.cuda.empty_cache()
        print("Allocated:", torch.cuda.memory_allocated()/1024**2)
        print("Reserved:", torch.cuda.memory_reserved()/1024**2)
        return {
            "response": response.output_text,
            "question": text,
            "n_channels": n_channels,
            "sampwidth": sampwidth,
            "framerate": framerate,
            "pcm_b64": pcm_b64
        }
    except Exception as e:
        print("ERROR:", e)
        return {
            "error": str(e),
            "debug_audio": debug_path
        }