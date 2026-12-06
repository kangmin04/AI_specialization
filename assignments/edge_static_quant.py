# =========================================================================
# Conv 까지 포함한 INT8 "정적 양자화" (Post-Training Static Quantization)
#
# 동적 양자화(edge_measure.py) 와 차이
#   동적: Linear 가중치만 int8, 입력은 추론할 때마다 범위를 재서 그때그때 int8 로 변환
#   정적: Conv + Linear 전부 int8, 입력(활성화) 범위도 "미리" 재서 고정
#         -> 층 사이를 흐르는 값도 int8 그대로 넘어감 (중간에 float32 로 안 돌아감)
#
# 순서 (5단계)
#   1) 모델 입구/출구에 QuantStub / DeQuantStub 달기
#   2) Conv + BN + ReLU 합치기 (fuse)
#   3) qconfig 지정 + prepare (관측기 observer 부착)
#   4) calibration: 학습 데이터 몇 백 장을 흘려서 층별 값 범위(min/max) 기록
#   5) convert: 기록된 범위로 scale / zero point 계산 -> 진짜 int8 모델로 교체
#
# 전제: gender_cnn.pth 가 같은 폴더에 있고, SPLIT_SEED 가 학습 코드와 같아야 함
# * torch.ao.quantization 이 torchao 로 옮겨간다는 경고가 뜨는데 지금은 정상 동작함
# =========================================================================
import copy
import io
import os
import time

import kagglehub
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.ao.quantization import DeQuantStub, QuantStub
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "gender_cnn.pth")
SPLIT_SEED = 1          # face_detect_code.py 의 random_state 와 같게
N_CALIB_BATCHES = 8     # calibration 에 쓸 배치 수 (64 x 8 = 512장)

# ARM CPU (Apple Silicon, 스마트폰) 용 양자화 백엔드. x86 PC 라면 "x86"
torch.backends.quantized.engine = "qnnpack"


# =========================================================================
# 0. 모델 (학습 때와 같은 구조) + 가중치 로드
# =========================================================================
def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )

def build_model():
    return nn.Sequential(
        conv_block(3, 32),
        conv_block(32, 64),
        conv_block(64, 128),
        nn.Flatten(),
        nn.Linear(128 * 8 * 8, 128),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(128, 1),
    )

fp32_model = build_model()
fp32_model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
fp32_model.eval()


# =========================================================================
# 데이터: calibration 용(train 일부) + 평가용(val)
# calibration 은 train 에서 뽑음 -> val 은 끝까지 "처음 보는 시험지" 로 남겨둠
# =========================================================================
path = kagglehub.dataset_download("roshan81/ageutk")
df = pd.read_csv(os.path.join(path, "ageutk_full.csv"))
df = df[(df["age"] >= 20) & (df["age"] <= 49)].reset_index(drop=True)
img_dir = os.path.join(path, "UTKFace", "UTKFace", "UTKFace")
train_df, val_df = train_test_split(df, test_size=0.3, stratify=df["gender"], random_state=SPLIT_SEED)

# calibration 도 val_tf (증강 X) -> 실제 추론 때 들어올 입력과 같은 분포로 범위를 재야 하니까
val_tf = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3),
])

class FaceDataset(Dataset):
    def __init__(self, df, transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(os.path.join(img_dir, row["files"])).convert("RGB")
        return self.transform(img), torch.tensor(row["gender"], dtype=torch.float32)

calib_loader = DataLoader(FaceDataset(train_df, val_tf), batch_size=64, shuffle=True)
val_loader = DataLoader(FaceDataset(val_df, val_tf), batch_size=256)


# =========================================================================
# 1) QuantStub / DeQuantStub 달기
#
# 정적 양자화 모델은 안에서 int8 텐서만 주고받음
# 그런데 바깥(이미지 입력, logit 출력)은 float32
#   QuantStub   : 입구에서 float32 -> int8 로 바꾸는 문
#   DeQuantStub : 출구에서 int8 -> float32 로 되돌리는 문
# (prepare 전에는 아무것도 안 하는 빈 층, convert 후에 진짜 변환 층으로 바뀜)
# =========================================================================
class QuantWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.quant = QuantStub()
        self.model = model
        self.dequant = DeQuantStub()

    def forward(self, x):
        return self.dequant(self.model(self.quant(x)))

q_model = QuantWrapper(copy.deepcopy(fp32_model))  # 원본은 비교용으로 남겨둠
q_model.eval()


# =========================================================================
# 2) Fuse: Conv + BN + ReLU 를 층 하나로 합치기
#
# BN 은 추론 때 y = γ·(x − μ)/σ + β 로 "고정된 일차식" 이라서
# 바로 앞 Conv 의 가중치/편향에 미리 곱하고 더해 넣을 수 있음 (BN folding)
#   -> 층이 3개에서 1개로 줄어듦 = 연산 횟수 감소 + int8 <-> float 변환 지점 감소
#   -> 합치지 않으면 Conv 출력을 int8 로 반올림한 뒤 BN 을 또 계산해서 오차가 쌓임
# Linear + ReLU 도 같은 이유로 합침
#
# 이름은 Sequential 안의 위치 경로: "model.0.0" = 첫 conv_block 의 0번째(Conv)
# =========================================================================
fuse_list = [
    ["model.0.0", "model.0.1", "model.0.2"],  # conv1 + bn1 + relu
    ["model.1.0", "model.1.1", "model.1.2"],  # conv2 + bn2 + relu
    ["model.2.0", "model.2.1", "model.2.2"],  # conv3 + bn3 + relu
    ["model.4", "model.5"],                   # fc1 + relu
]
torch.ao.quantization.fuse_modules(q_model, fuse_list, inplace=True)


# =========================================================================
# 3) qconfig + prepare: 각 층에 관측기(observer) 달기
#
# qconfig = "어떻게 양자화할지" 설정
#   활성화: 값 범위를 관측해서 per-tensor scale 결정
#   가중치: 출력 채널별(per-channel)로 scale 을 따로 둠 -> 채널마다 값 크기가 달라도 정밀도 유지
# prepare = 각 층 출력에 observer 를 붙임. observer 는 지나가는 값의 min/max 를 기록만 함
# =========================================================================
q_model.qconfig = torch.ao.quantization.get_default_qconfig("qnnpack")
torch.ao.quantization.prepare(q_model, inplace=True)


# =========================================================================
# 4) Calibration: 실제 데이터를 흘려서 층별 값 범위 기록
#
# 동적 양자화는 범위를 "추론할 때마다" 쟀다면, 정적은 여기서 "한 번" 재고 고정
#   -> 추론 때 범위 계산 비용 X (그래서 더 빠를 수 있음)
#   -> 대신 calibration 데이터가 실제 입력을 잘 대표해야 함
#      (밝은 사진만 넣고 재면 어두운 사진이 왔을 때 범위 밖으로 잘려서 오차 커짐)
# 가중치 업데이트 X, 그냥 forward 만 (학습 아님)
# =========================================================================
with torch.no_grad():
    for i, (x, _) in enumerate(calib_loader):
        q_model(x)
        if i + 1 >= N_CALIB_BATCHES:
            break


# =========================================================================
# 5) Convert: 진짜 int8 모델로 교체
#
# observer 가 기록한 min/max 로 층마다 scale(s), zero point(z) 계산
#   실수 r ≈ s × (q − z),  s = (max − min) / 255
# 그리고 Conv/Linear 를 int8 연산 층(quantized::conv2d 등)으로 바꿔 끼움
# =========================================================================
torch.ao.quantization.convert(q_model, inplace=True)
print(q_model)  # QuantizedConvReLU2d, QuantizedLinearReLU 등으로 바뀐 것 확인


# =========================================================================
# 측정: 크기 / 지연시간 / 정확도 (edge_measure.py 와 같은 방식)
# =========================================================================
def model_size_mb(m):
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    return len(buf.getvalue()) / 1e6

def latency_ms(m, n_warmup=30, n_runs=300):
    torch.set_num_threads(1)  # 엣지 기기 가정 + 공정한 비교
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        for _ in range(n_warmup):
            m(x)
        start = time.perf_counter()
        for _ in range(n_runs):
            m(x)
        end = time.perf_counter()
    torch.set_num_threads(os.cpu_count())
    return (end - start) / n_runs * 1000

def accuracy(m):
    correct, n = 0, 0
    with torch.no_grad():
        for x, y in val_loader:
            correct += ((m(x).squeeze(1) > 0).float() == y).sum().item()
            n += len(y)
    return correct / n

results = {}
for name, m in [("FP32", fp32_model), ("INT8-static", q_model)]:
    results[name] = {
        "Size(MB)": model_size_mb(m),
        "Latency(ms)": latency_ms(m),
        "Val Acc": accuracy(m),
    }

print(pd.DataFrame(results).T.round(4))
fp, q = results["FP32"], results["INT8-static"]
print(f"\n크기 {fp['Size(MB)'] / q['Size(MB)']:.2f}배 축소 / "
      f"속도 {fp['Latency(ms)'] / q['Latency(ms)']:.2f}배 / "
      f"정확도 변화 {(q['Val Acc'] - fp['Val Acc']) * 100:+.2f}%p")
