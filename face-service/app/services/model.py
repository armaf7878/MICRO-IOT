import torch
import os
from dotenv import load_dotenv
from faster_whisper import WhisperModel
from facenet_pytorch import MTCNN, InceptionResnetV1
from openai import OpenAI
from vieneu import Vieneu
from ultralytics import YOLO
load_dotenv("C:/MICRO-SERVICE/face-service/app/.env")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

mtcnn = MTCNN(
    image_size=160,
    margin=20,
    keep_all=False,
    device=device
)

facenet = InceptionResnetV1(
    pretrained="vggface2"
).eval().to(device)

whisper_model = WhisperModel(
    "medium",
    device="cpu",
    compute_type="int8"
)

tts = Vieneu()

openAI_init = OpenAI(
    api_key = os.getenv("OPENAI_API_KEY")
)

YOLO_DETECT = YOLO("yolov8n.pt")

print(torch.cuda.memory_summary())