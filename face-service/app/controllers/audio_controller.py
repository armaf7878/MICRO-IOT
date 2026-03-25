from fastapi import UploadFile, HTTPException
from typing import List, Dict
from app.services.audio_service import speech_to_text_service

async def speech_to_text(audio: UploadFile, old_conversation:List[Dict[str, str]]):
    if not audio:
        raise HTTPException(status_code=400, detail="Audio Not Recieved !")
    
    
    try: 
        result =  speech_to_text_service(audio, old_conversation)
    except ValueError as e:
        if(str(e) == "No Voice Detect"):
            raise HTTPException(status_code=404 , detail=str(e))
        else:
            raise HTTPException(status_code=400 , detail=str(e))
    if(result.get('guard_mode_active')):
        return{
            "guard_mode_active": True
        }
    response_assistant = result.get("response")
    return{
        "conversation":[
            {
                "role": "user",
                "content": result.get("question")
            },
            {
                "role": "assistant",
                "content": response_assistant
            }
        ],

        "audio_parameter":{
            "n_channels": result.get("n_channels"),
            "sampwidth": result.get("sampwidth"),
            "framerate": result.get("framerate"),
            "pcm_b64": result.get("pcm_b64")
        },

         "guard_mode_active": False
        
    }