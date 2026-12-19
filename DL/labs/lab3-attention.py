import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Arial Unicode MS"   # 그래프 한글 깨짐 방지 (mac)

V = 26            # 글자 종류: a~z
START = 26        # "이제 쓰기 시작해"를 뜻하는 특수 글자 (번호 26)
MAX_LEN = 20      # 학습할 때 쓰는 최대 문자열 길이

def make_batch(L, B=128):
    src = torch.randint(V, (B, L))      # 길이 L짜리 랜덤 문자열 B개
    tgt = src.flip(1)                   # 정답: 좌우로 뒤집은 것
    return src, tgt

# B = 한 번에 푸는 문제(문자열) 개수. 코드에서는 128
# - L = 문자열 하나의 글자 수. "kfb"면 3
# - H = 메모장 칸 수. 64

class Seq2Seq(nn.Module):
    def __init__(self, H, use_attention:bool):
        super().__init__()
        self.use_attention = use_attention
        self.emb = nn.Embedding(V + 1, H)
        self.encoder = nn.GRU(H, H, batch_first=True) #  GRU: multi-layer gated recurrent unit (GRU) RNN
        self.decoder = nn.GRU(H,H, batch_first = True)
        self.W = nn.Linear(H, H, bias=False)
        self.out = nn.Linear(2 * H if use_attention else H, V)

    # src : B, L 문자열 128개, 글자 3개 
    def encode(self, src):
        # self.emb(src)로 글자 3개를 각각 숫자 64ㅈ개짜리 벡터로. 
        # encoder : 그 벡터를 하나씩 읽으며 메모를 고쳐쓴다. (RNN임)
        return self.encoder(self.emb(src))
    
    def decode(self, prev, s, enc_h):                      # prev: 직전에 쓴 글자들 (B, T)
        dec_s, s = self.decoder(self.emb(prev), s)         # decoder 메모들 (B, T, H)
        #  prev: 바로 전에 쓴 글
        #  오른쪽 s: 지금까지의 내 메모
        #  왼쪽 s: 새로 고쳐 쓴 메모 
        #  dec_s: 글자를 쓸 때마다의 메모를 모아둔 것
        a = None
        if self.use_attention:
            score = self.W(dec_s) @ enc_h.transpose(1,2) # 내 메모와 각 메모를 같은 칸끼리 곱해서 더함 
            a = score.softmax(dim = -1) # [0, 3, 1] 이렇게 나온 score을 softmax로 [0.04, 0.84, 0.11]
            c = a @ enc_h # 필요한 메모를 비율만큼 꺼내오기 
            dec_s = torch.cat([dec_s, c], dim = -1)
        return self.out(dec_s), s, a
