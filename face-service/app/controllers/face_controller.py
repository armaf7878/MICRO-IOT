from fastapi import UploadFile, HTTPException
from app.services.face_service import extract_face_embedding

async def extract_embedding(image: UploadFile):
    if not image:
        raise HTTPException(status_code=400, detail="Image not received")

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
