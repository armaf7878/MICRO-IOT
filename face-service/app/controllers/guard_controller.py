from fastapi import UploadFile, HTTPException
from app.services.guard_service import Count_People

async def guard_dectect(image: UploadFile):
    if not image:
        raise HTTPException(status_code=400, detail="Image not received")

    image_bytes = await image.read()

    try:
        num_people = Count_People(image_bytes)
    except ValueError as e:
        print("Guard Error:", e)
        raise HTTPException(status_code=400 , detail=str(e))
            

    return {
        "num_people": num_people
    }
