import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import transforms

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "gender_cnn.pth")
MY_FACE = os.path.join(BASE, "my_face_conv.jpg") 

# Same structure in train mode 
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
model.load_state_dict(torch.load(MODEL_PATH, map_location=device)) 
model = model.to(device)
model.eval() # ture every layer training = false -> No Dropout + No BatchNorm

val_tf = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3),
])

# Transpose image
img = ImageOps.exif_transpose(Image.open(MY_FACE)).convert("RGB") # apply EXIF rotation (iPhone photo) + unify to 3 channels

gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY) 
cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml") # pretrained face detector from cv
faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(100, 100))
x, y, w, h = max(faces, key=lambda f: f[2] * f[3]) # pick the largest face

s = int(w * 1.4) # square side = 1.4x face box (include forehead~chin like UTKFace)
cx, cy = x + w / 2, y + h / 2 # face center
W, H = img.size
x0 = int(min(max(cx - s / 2, 0), W - s)) # keep the square inside the photo
y0 = int(min(max(cy - s / 2, 0), H - s))
face = img.crop((x0, y0, x0 + s, y0 + s)) # square face crop
face.save(os.path.join(BASE, "my_face_crop.jpg")) # save the actual model input (for report)

x = val_tf(face).unsqueeze(0).to(device) # same transform as validation + add batch dim -> (1, 3, 64, 64)
with torch.no_grad():
    p_female = torch.sigmoid(model(x)).item()

gender = "여" if p_female >= 0.5 else "남"
prob = p_female if gender == "여" else 1 - p_female
print(f"예측 성별: {gender} / 확률: {prob:.4f}")