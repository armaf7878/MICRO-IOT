import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

from fastapi import FastAPI
from app.api.routes.face import router as face_router
from app.api.routes.audio import router as audio_router
from app.api.routes.guard import router as guard_router
import torch

app = FastAPI()
print(torch.cuda.is_available())
print(torch.version.cuda)
print(torch.cuda.get_device_name(0))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
app.include_router(face_router, prefix="/micro-service")
app.include_router(audio_router, prefix="/audio")
app.include_router(guard_router, prefix="/guard-mode")
