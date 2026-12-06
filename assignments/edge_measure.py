# =========================================================================
# 엣지 배포 관점 효율 측정
#   ① FP32 원본 모델: FLOPs, 파라미터 수, 모델 크기, 추론 지연시간, val 정확도
#   ② INT8 동적 양자화 모델: 같은 지표를 재서 원본과 비교
#   + 층별 "파라미터 비중 vs 연산량 비중" 그래프
#
# 전제: 학습 코드(face_detect_code.py)로 만든 gender_cnn.pth 가 같은 폴더에 있어야 함
#       분할 seed(random_state) 도 학습 때와 똑같이 맞춰야 같은 val set 으로 평가됨
# =========================================================================
import io
import os
import time

import kagglehub
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torch.utils.flop_counter import FlopCounterMode
from torchvision import transforms

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "gender_cnn.pth")
SPLIT_SEED = 1  # face_detect_code.py 의 train_test_split(random_state=1) 과 반드시 같게!

# 양자화된 연산은 CPU 에서만 돌아감 (mps/cuda 지원 X)
# + 엣지 기기는 보통 GPU 없이 CPU 로 추론하니까 비교도 CPU 기준으로 하는 게 맞음
device = "cpu"


# =========================================================================
# 0. 모델 구조 + 가중치 불러오기 (학습 때와 완전히 같은 구조여야 함)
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

model = build_model()
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()  # Dropout 끄고 BN 은 저장된 통계 사용 -> 측정은 항상 추론 모드에서


# =========================================================================
# 1. val set 준비 (학습 때와 같은 20~49세 필터 + 같은 seed 로 7:3 분할)
#    -> 양자화 전/후 정확도를 "같은 시험지"로 비교하기 위함
# =========================================================================
path = kagglehub.dataset_download("roshan81/ageutk")
df = pd.read_csv(os.path.join(path, "ageutk_full.csv"))
df = df[(df["age"] >= 20) & (df["age"] <= 49)].reset_index(drop=True)
img_dir = os.path.join(path, "UTKFace", "UTKFace", "UTKFace")
_, val_df = train_test_split(df, test_size=0.3, stratify=df["gender"], random_state=SPLIT_SEED)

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

val_loader = DataLoader(FaceDataset(val_df, val_tf), batch_size=256)


# =========================================================================
# 2. 측정 함수들
# =========================================================================

# ---- (a) FLOPs: 이미지 1장 추론에 드는 부동소수점 연산 횟수 ----
# FlopCounterMode -> torch 내장 (thop 같은 외부 라이브러리 설치 X)
# with 블록 안에서 실행된 연산(conv, matmul)을 가로채서 FLOPs 를 세어 줌
# 곱셈 1번 + 덧셈 1번 = MAC(multiply-accumulate) 1번 = 2 FLOPs 로 셈
# BN, ReLU, MaxPool 같은 가벼운 연산은 안 셈 (conv/matmul 에 비해 무시할 수준)
def count_flops(m):
    x = torch.randn(1, 3, 64, 64)  # 배치 1 = 이미지 한 장 기준
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            m(x)
    return fc.get_total_flops()


# ---- (b) 파라미터 수 ----
# numel() = 텐서 안의 원소 개수. 모든 층의 weight, bias 를 다 더함
def count_params(m):
    return sum(p.numel() for p in m.parameters())


# ---- (c) 모델 크기 (MB) ----
# 실제로 저장했을 때 파일이 몇 바이트인지 = 엣지 기기 저장공간/메모리에 올라가는 양
# 디스크에 파일을 만들지 않고 메모리 버퍼(BytesIO)에 저장해서 길이만 잼
# 주의: 양자화 모델은 int8 가중치를 내부 packed 형식으로 들고 있어서 parameters() 로는 안 잡힘
#       -> 파라미터 개수가 아니라 "저장된 바이트"로 재야 양자화 효과가 보임
def model_size_mb(m):
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    return len(buf.getvalue()) / 1e6


# ---- (d) 추론 지연시간 (ms / 이미지 1장) ----
# 엣지 상황 = 카메라에서 한 장씩 들어옴 -> 배치 1 로 측정
# warm-up: 처음 몇 번은 메모리 할당, 캐시 등 때문에 느림 -> 버리고 시작
# 여러 번 반복한 평균: 한 번만 재면 OS 스케줄링 같은 잡음이 커서 들쭉날쭉
# 스레드 1개 고정: 노트북 CPU 코어를 다 쓰면 엣지 기기 성능과 동떨어짐 + 비교를 공정하게
def latency_ms(m, n_warmup=30, n_runs=300):
    torch.set_num_threads(1)
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        for _ in range(n_warmup):
            m(x)
        start = time.perf_counter()  # time.time() 보다 해상도가 높은 시계
        for _ in range(n_runs):
            m(x)
        end = time.perf_counter()
    torch.set_num_threads(os.cpu_count())  # 정확도 평가는 빨리 끝나게 원복
    return (end - start) / n_runs * 1000


# ---- (e) val 정확도 ----
# 학습 코드의 run_epoch(train=False) 와 같은 방식 (logit > 0 <=> sigmoid > 0.5)
def accuracy(m):
    correct, n = 0, 0
    with torch.no_grad():
        for x, y in val_loader:
            pred = (m(x).squeeze(1) > 0).float()
            correct += (pred == y).sum().item()
            n += len(y)
    return correct / n


# =========================================================================
# 3. INT8 동적 양자화 (Dynamic Quantization)
#
# - 양자화: float32(4바이트) 값을 int8(1바이트) 정수로 근사해서 저장/계산
#     실수 r ≈ s × (q − z)
#       q : int8 정수 (-128 ~ 127, 256단계)
#       s : scale (정수 한 칸이 실수로 얼마인지)
#       z : zero point (실수 0 이 어느 정수에 대응하는지)
#     예) 가중치 범위가 [-0.5, 0.5] 면 s = 1 / 255 ≈ 0.0039
#         -> 각 가중치는 최대 s/2 ≈ 0.002 오차로 반올림됨
#
# - "동적" 의 의미
#     가중치 : 미리(지금) int8 로 변환해서 저장
#     입력(활성화) : 추론할 때마다 그 입력의 min/max 로 scale 을 "그때그때" 계산해서 int8 로 변환
#     -> int8 × int8 행렬곱 (int32 로 누적) -> 결과는 다시 float32 로 되돌려서 다음 층에 넘김
#     -> 재학습도, 보정용 데이터(calibration)도 필요 없음 = 제일 간단한 양자화
#
# - {nn.Linear} 만 지정한 이유
#     PyTorch 동적 양자화는 Linear / LSTM 계열만 지원, Conv2d 는 지원 X
#     (Conv 까지 int8 로 하려면 calibration 이 필요한 "정적 양자화" 를 써야 함)
#
# - qnnpack: ARM CPU (Apple Silicon, 스마트폰) 용 양자화 연산 백엔드
#   (x86 PC 라면 "x86" 또는 "fbgemm")
#
# * 실행하면 torch.ao.quantization 이 앞으로 torchao 로 옮겨간다는 경고가 뜨는데 지금은 정상 동작함
# =========================================================================
if "qnnpack" in torch.backends.quantized.supported_engines:
    torch.backends.quantized.engine = "qnnpack"

q_model = torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
q_model.eval()


# =========================================================================
# 4. 측정 + 비교 표 출력
# =========================================================================
# FLOPs 는 FP32 모델로 한 번만 잼
#   양자화해도 곱셈/덧셈 "횟수" 는 그대로 (자료형만 float32 -> int8 로 바뀜)
#   그런데 FlopCounterMode 는 양자화된 Linear 연산(quantized::linear_dynamic)을 못 알아봐서
#   q_model 로 재면 fc1, fc2 몫(약 2.1M)이 빠진 82.6M 이 나옴 -> 줄어든 게 아니라 "못 센 것"
flops = count_flops(model)

results = {}
for name, m in [("FP32", model), ("INT8-dynamic", q_model)]:
    results[name] = {
        "FLOPs(M)": flops / 1e6,
        "Size(MB)": model_size_mb(m),
        "Latency(ms)": latency_ms(m),
        "Val Acc": accuracy(m),
    }

# 파라미터 수는 FP32 모델 기준 (양자화해도 "개수" 는 같고 1개당 바이트만 4 -> 1)
print(f"Params: {count_params(model):,}")
print(pd.DataFrame(results).T.round(4))

fp, q = results["FP32"], results["INT8-dynamic"]
print(f"\n크기 {fp['Size(MB)'] / q['Size(MB)']:.2f}배 축소 / "
      f"지연시간 {fp['Latency(ms)'] / q['Latency(ms)']:.2f}배 / "
      f"정확도 변화 {(q['Val Acc'] - fp['Val Acc']) * 100:+.2f}%p")


# =========================================================================
# 5. 층별 파라미터 비중 vs 연산량(MAC) 비중
#
# forward hook: 층이 forward 를 실행한 "직후" 자동으로 호출되는 함수
#   -> 그 층의 입력/출력 shape 를 보고 MAC 을 직접 계산
#
# Conv2d MAC = (출력 원소 수) × (출력 원소 1개 만드는 데 드는 곱셈 수)
#            = (C_out × H_out × W_out) × (C_in × k × k)
#   -> 3×3 필터를 이미지의 "모든 위치" 에서 반복해서 씀 -> 가중치는 적어도 연산은 많음
# Linear MAC = in_features × out_features
#   -> 가중치 하나를 딱 한 번만 씀 -> 가중치는 많아도 연산은 적음
# =========================================================================
layer_stats = []  # (이름, 파라미터 수, MAC)

def make_hook(name):
    def hook(module, inp, out):
        if isinstance(module, nn.Conv2d):
            k = module.kernel_size[0] * module.kernel_size[1]
            mac = out.numel() * module.in_channels * k  # 배치 1 이라 out.numel() = C_out×H×W
        else:  # nn.Linear
            mac = module.in_features * module.out_features
        params = sum(p.numel() for p in module.parameters())
        layer_stats.append((name, params, mac))
    return hook

# 측정 대상 층에만 hook 등록 (named_modules -> "0.0", "4" 같은 Sequential 안 경로 이름)
handles = []
pretty = {"0.0": "conv1", "1.0": "conv2", "2.0": "conv3", "4": "fc1", "7": "fc2"}
for name, module in model.named_modules():
    if name in pretty:
        handles.append(module.register_forward_hook(make_hook(pretty[name])))

with torch.no_grad():
    model(torch.randn(1, 3, 64, 64))
for h in handles:
    h.remove()  # hook 은 다 쓰면 떼어줘야 이후 추론에 영향 X

names = [s[0] for s in layer_stats]
total_p = sum(s[1] for s in layer_stats)
total_mac = sum(s[2] for s in layer_stats)
p_ratio = [s[1] / total_p * 100 for s in layer_stats]
mac_ratio = [s[2] / total_mac * 100 for s in layer_stats]

print("\n층별 비중")
for n_, p_, m_ in zip(names, p_ratio, mac_ratio):
    print(f"  {n_:6s} params {p_:5.1f}%   MAC {m_:5.1f}%")
print(f"  total MAC {total_mac:,} (x2 = {total_mac * 2:,} FLOPs)")

# 막대 그래프: 같은 층에서 두 비중이 얼마나 다른지 한눈에
xs = range(len(names))
w = 0.38
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar([i - w / 2 for i in xs], p_ratio, w, label="Params (%)")
ax.bar([i + w / 2 for i in xs], mac_ratio, w, label="MACs (%)")
ax.set_xticks(list(xs))
ax.set_xticklabels(names)
ax.set_ylabel("share (%)")
ax.set_title("Params vs Compute per layer")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(BASE, "edge_layer_share.png"))
plt.show()
