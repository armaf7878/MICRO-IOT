from fastapi import UploadFile, HTTPException
from app.services.face_service import extract_face_embedding
import os
import shutil
import tempfile
from datetime import datetime
async def extract_embedding(image: UploadFile):
    if not image:
        raise HTTPException(status_code=400, detail="Image not received")

    #os.makedirs("debug_image", exist_ok=True)

    # debug_path = f"debug_image/image_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"

    # with open(debug_path, "wb") as f:
    #     shutil.copyfileobj(image.file, f)

    # print("Saved debug image to:", debug_path) 

    image_bytes = await image.read()

    try:
        embedding = extract_face_embedding(image_bytes)
    except ValueError as e:
        if(str(e) == "Invalid image"):
            raise HTTPException(status_code=415 , detail=str(e))
        if(str(e) == "No face detected"):
            raise HTTPException(status_code=404  , detail=str(e))
        else:
            raise HTTPException(status_code=400 , detail=str(e))

    return {
        "model": "facenet-inceptionresnetv1",
        "dimension": len(embedding),
        "embedding": embedding
    }
