from fastapi import APIRouter, UploadFile, File
from app.controllers.guard_controller import guard_dectect
router = APIRouter()

@router.post("/count_people")
async def guard_route(image: UploadFile = File(...)):
    return await guard_dectect(image)