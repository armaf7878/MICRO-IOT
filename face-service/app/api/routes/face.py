from fastapi import APIRouter, UploadFile, File
from app.controllers.face_controller import extract_embedding
router = APIRouter()

@router.post("/embedding")
async def embedding_route(image: UploadFile = File(...)):
    return await extract_embedding(image)

@router.get("/text")
async def text():
    return {
        "text": "Hello"
    }