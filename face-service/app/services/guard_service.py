import numpy as np
import torch
import cv2
from PIL import Image
from app.services.model import YOLO_DETECT

def Count_People(image_bytes: bytes):
    np_img = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(np_img, cv2.IMREAD_COLOR)
    results  = YOLO_DETECT(img)
    persons = []
    for box in results[0].boxes:
        if int(box.cls[0]) == 0:
            persons.append(box)
    num_people = len(persons)
    print(f"Số người trong ảnh: {num_people}")

    return num_people