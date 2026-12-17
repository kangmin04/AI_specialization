import torch
import torch.nn as nn #신경망 구성 
import torch.nn.functional as F
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Arial Unicode MS"   # 그래프 한글 깨짐 방지 (mac)
torch.manual_seed(0) # seed for generating random numbers on all devices

# 클래스로 모델을 정의하고 가중치를 그 객체 안에 저장하는 게 PyTorch의 표준 방식
# 모델엔 항상 계속 기억해야하는 값 (가중치) + 그 값으로 하는 계산이 들어가 있어야한다!!! 

# Base class for all neural network module. Your models should also subclass this class.
class MyRNN(nn.Module):
    def __init__(self, V, H):
        super().__init__()
        self.H = H
        # self.W_xh = nn.Linear(...)라고 쓰는 순간, nn.Module이 "이건 학습할 가중치"라고 자동으로 등록해줌 (nn.module 상속하는 이유다)
        # nn.Linear는 안에서 W @ x + b를 계산
        self.W_xh = nn.Linear(V, H) # 순서대로 input크기, output 크기 
        self.W_hh = nn.Linear(H, H, bias=False)
        self.W_hy = nn.Linear(H, V)

    def forward(self, x, h):
        ys = []
        for x_t in x:
            h = torch.tanh(self.W_xh(x_t) + self.W_hh(h))
            ys.append(self.W_hy(h))
        return torch.stack(ys), h
    # 자료구조 스택(LIFO)이 아니라, 여러 텐서를 새 차원으로 쌓아 하나로 만드는 함수.
    # 크기 (V,)짜리 T개가 든 리스트가 (T, V) 텐서 하나가 됩니다. 이래야 F.cross_entropy에 한 번에 넣을 수 있다. 

#1. 가중치는 어디서 가져오나
# 가져오는 게 아니라 그 자리에서 랜덤으로 만듭니다. 
# nn.Linear(V, H)를 실행하면 (H, V) 크기의 랜덤 행렬이 생기고, 학습하면서 opt.step()이 그 값을 고쳐요. 파일에서 가져오는 건 이미 학습된 모델을 load_state_dict로 불러올 때뿐입니다.

# 학습목적이 아닌 원래의 RNN은 다음과같이 구성한다. 
# nn.RNN(V, H)는 랜덤 가중치를 새로 만드는 코드
# forward는 학습할때마다 실행되니, 매번 새 가중치로 바뀌게 됨!! 
# class MyRNN(nn.Module):
#     def __init__(self, V, H):
#         super().__init__()
#         self.H = H
#         self.rnn = nn.RNN(V, H)       # 만들기: W_xh, W_hh가 이 안에 생긴다
#         self.W_hy = nn.Linear(H, V)   # 메모 → 글자 점수. nn.RNN에는 없어서 직접 만든다

#     def forward(self, x, h):
#         hs: 모든 시점의 메모, 크기 (T, H),  h: 마지막 메모, 크기 (1, H)
#         hs, h = self.rnn(x, h)        # 쓰기: for문 전체가 이 한 줄
#         return self.W_hy(hs), h


text = "hello world. hello deep learning. hello rnn. "
chars = sorted(set(text))
# print(chars)
V = len(chars)
ids = torch.tensor([chars.index(c) for c in text])
# print(ids.shape)

x = F.one_hot(ids[:-1], V).float() # 입력: 마지막 글자 빼고 전부 
y = ids[1:] # 정답: 첫 글자 뺴고 전부 

model = MyRNN(V, H=64) # __init__ 실행: 가중치를 만든다 (딱 1번)
opt = torch.optim.Adam(model.parameters(), lr = 0.01)

# print(model)
# print(opt)

for step in range(301):
    logits, _ = model(x, torch.zeros(model.H)) # forward 실행 : 입력을 넣어 계산한다 
    # logis
    loss = F.cross_entropy(logits, y)
    opt.zero_grad()
    # print(model.W_hh.weight[0, 0].item(), model.W_hh.weight.grad is None) 이땐 gradient없어서 True나오는데
    loss.backward()
    # print(model.W_hh.weight[0, 0].item(), model.W_hh.weight.grad is None) backward 후 gradient 생겨서 false
    opt.step() #single optimization step
    if step % 100 == 0:
        print(f"step {step:3d}  loss {loss.item():.3f}")

torch.save(model.state_dict(), "rnn.pth")
# model.load_state_dict(torch.load("rnn.pth"))    # 학습된 값으로 덮어쓴다

# Context-manager that disables gradient calculation.
# Disabling gradient calculation is useful for inference, when you are sure that you will not call Tensor.backward(). It will reduce memory consumption for computations
@torch.no_grad()
def generate(n, keep_memory):
    out, h = "h", torch.zeros(model.H)
    for _ in range(n):
        # 마지막에 쓴 글자를 번호로 다시 one-hot으로 
        x_t  = F.one_hot(torch.tensor([chars.index(out[-1])]), V).float()
        logits, h = model(x_t, h) #이전메모를 넣고, 새 메모 h를 받는것. 
        if not keep_memory:
            h = torch.zeros(model.H)             # 비교용: 매번 메모장을 h를 초기화한다 -> h 다음을 e로 제시했는데 이후에 그럼 he 기억이 없고 h부터 다시하게되서, eee만 나옴 
        out += chars[logits[-1].argmax()]        # 점수가 제일 높은 칸의 번호를 argmax로 찾고 인덱스로 접ㄱ근하여 글자 찾음
    return out

print("메모 있음:", generate(43, keep_memory=True))
print("메모 없음:", generate(43, keep_memory=False))