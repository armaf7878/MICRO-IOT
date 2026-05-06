import numpy as np
import torch
import cv2
from PIL import Image
from app.services.model import mtcnn, facenet, device

def extract_face_embedding(image_bytes: bytes):
    # bytes → numpy image
    np_img = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(np_img, cv2.IMREAD_COLOR)
    
    if img is None:
        raise ValueError("Invalid image")

    # BGR → RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)

    # Detect + align face
    face_tensor = mtcnn(pil_img)

    if face_tensor is None:
        raise ValueError("No face detected")

    # Add batch dimension
    face_tensor = face_tensor.unsqueeze(0).to(device)

    # FaceNet embedding
    with torch.no_grad():
        embedding = facenet(face_tensor)

    # Convert to numpy
    embedding = embedding.squeeze().cpu().numpy()

    # L2 normalize (RẤT QUAN TRỌNG)
    embedding = embedding / np.linalg.norm(embedding)

    return embedding.tolist()
