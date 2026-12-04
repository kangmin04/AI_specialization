import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import transforms

# 스크립트가 있는 폴더 기준 -> 어디서 실행하든 같은 파일을 찾음
BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "gender_cnn.pth")
MY_FACE = os.path.join(BASE, "my_face_conv.jpg")  # 원본 my_face.jpg 는 HEIC 라 sips 로 JPEG 변환한 것


# 학습 때와 "완전히 같은" 구조 (state_dict 는 가중치만 있고 구조는 없음)
def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )

model = nn.Sequential(
    conv_block(3, 32),
    conv_block(32, 64),
    conv_block(64, 128),
    nn.Flatten(),
    nn.Linear(128 * 8 * 8, 128),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(128, 1),
)

device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))  # 저장된 가중치 채우기
model = model.to(device)
model.eval()  # Dropout 끄고 BatchNorm 은 저장된 통계 사용

# 학습 때 val_tf 와 동일
val_tf = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3),
])

# EXIF 회전 정보 반영 (안 하면 아이폰 사진이 옆으로 누운 채로 들어감)
img = ImageOps.exif_transpose(Image.open(MY_FACE)).convert("RGB")

# 얼굴 검출 -> 1.4배 넓힌 정사각형으로 자르기 (UTKFace 구도와 비슷하게)
gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(100, 100))
x, y, w, h = max(faces, key=lambda f: f[2] * f[3])   # 가장 큰 얼굴

s = int(w * 1.4)                                      # 정사각형 한 변
cx, cy = x + w / 2, y + h / 2                         # 얼굴 중심
W, H = img.size
x0 = int(min(max(cx - s / 2, 0), W - s))              # 사진 밖으로 안 나가게 보정
y0 = int(min(max(cy - s / 2, 0), H - s))
face = img.crop((x0, y0, x0 + s, y0 + s))
face.save(os.path.join(BASE, "my_face_crop.jpg"))     # 보고서에 넣을 입력 사진

x = val_tf(face).unsqueeze(0).to(device)
with torch.no_grad():
    p_female = torch.sigmoid(model(x)).item()

gender = "여" if p_female >= 0.5 else "남"
prob = p_female if gender == "여" else 1 - p_female
print(f"예측 성별: {gender} / 확률: {prob:.4f}")