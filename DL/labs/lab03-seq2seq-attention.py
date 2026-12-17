# %% [markdown]
# # Lab03. Seq2Seq의 한계와 Attention (PyTorch)
#
# 문제: 랜덤 문자열 뒤집기   "kfbqa" → "aqbfk"
#   랜덤이라 찍어서 맞힐 수 없다. 입력을 전부 기억해야만 풀 수 있다.
#
# 이 파일에서 볼 것 3가지
#   1. seq2seq   : 읽는 RNN(encoder) + 쓰는 RNN(decoder)
#   2. 한계      : 입력 전체를 벡터 하나에 욱여넣어서, 길어지면 무너진다
#   3. attention : 쓸 때마다 입력을 다시 들춰보면 해결된다

# %%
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

# %%
# ============================================================
# 1. 모델
# ============================================================
# [encoder] 입력을 한 글자씩 읽으며 메모 h를 고쳐 쓴다 (lab02와 같다)
#     k → f → b → q → a
#     h1  h2  h3  h4  h5      h5 = 다 읽고 난 마지막 메모 = "context vector"
#
# [decoder] context vector를 받아서 답을 한 글자씩 쓴다. 쓸 때도 자기 메모 s를 고쳐 쓴다
#     START → a → q → b → f
#     s1      s2  s3  s4  s5  → 각각 a, q, b, f, k를 예측해야 한다
#
# ---- attention이 없으면 ----
# decoder가 입력에 대해 받는 건 h5 하나뿐이다.
# 책 한 권을 읽고 포스트잇 한 장에 요약한 뒤, 그 포스트잇만 보고 책을 다시 쓰는 셈이다.
#
# ---- attention이 있으면 ----
# encoder의 메모 h1~h5를 전부 남겨두고, 글자를 쓸 때마다 필요한 걸 다시 찾아본다.
#   ① 점수: 지금 내 상태 s_t와 각 메모 h_j가 얼마나 잘 맞나?   score_j = s_t · W · h_j  (내적)
#   ② 비율: 점수를 softmax로 "합이 1인 비율"로 바꾼다           a_j = softmax(score)_j
#   ③ 섞기: 그 비율대로 메모를 섞는다                            c_t = Σ_j a_j · h_j
#   ④ 예측: 내 상태 s_t와 찾아온 내용 c_t를 같이 보고 글자를 고른다
#
#   s_t : decoder가 t번째 글자를 쓸 때의 메모 ("지금 뭐가 필요하지?")
#   h_j : encoder가 j번째 글자를 읽은 직후의 메모
#   W   : s와 h를 비교하기 좋게 바꿔주는 가중치 (학습됨)
#   a_j : j번째 입력 글자를 몇 %나 볼지 (attention weight)
#   c_t : t번째 글자를 쓰기 위해 새로 찾아온 context. 글자마다 달라진다!

class Seq2Seq(nn.Module):
    def __init__(self, H, use_attention):
        super().__init__()
        self.use_attention = use_attention
        self.emb = nn.Embedding(V + 1, H)                  # 글자 번호 → 벡터 (학습되는 표)
        self.encoder = nn.GRU(H, H, batch_first=True)
        self.decoder = nn.GRU(H, H, batch_first=True)
        self.W = nn.Linear(H, H, bias=False)
        self.out = nn.Linear(2 * H if use_attention else H, V)

    def encode(self, src):                                 # src: (B, L)
        return self.encoder(self.emb(src))                 # 모든 메모 (B, L, H), 마지막 메모 (1, B, H)

    def decode(self, prev, s, enc_h):                      # prev: 직전에 쓴 글자들 (B, T)
        dec_s, s = self.decoder(self.emb(prev), s)         # decoder 메모들 (B, T, H)
        a = None
        if self.use_attention:
            score = self.W(dec_s) @ enc_h.transpose(1, 2)  # ① (B, T, L)  T번 쓸 때마다 입력 L칸에 점수
            a = score.softmax(dim=-1)                      # ② L칸의 합 = 1
            c = a @ enc_h                                  # ③ (B, T, H)
            dec_s = torch.cat([dec_s, c], dim=-1)          # ④ 내 상태 + 찾아온 내용
        return self.out(dec_s), s, a

# %%
# ============================================================
# 2. 학습과 평가
# ============================================================
# 학습할 때: decoder 입력으로 "자기가 쓴 글자" 대신 "정답 글자"를 한 칸 밀어서 넣어준다.
#     입력  START a q b f
#     정답  a     q b f k
#   초반엔 예측이 엉망이라, 틀린 글자를 계속 물고 가면 배우질 못하기 때문이다. (teacher forcing)
#
# 평가할 때: 정답을 모르니까 자기가 쓴 글자를 다시 입력으로 넣는다.

def train(H, use_attention, steps=3000):
    torch.manual_seed(0)
    model = Seq2Seq(H, use_attention)
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    for step in range(steps):
        L = torch.randint(1, MAX_LEN + 1, (1,)).item()     # 길이는 매번 랜덤 (1~20)
        src, tgt = make_batch(L)
        start = torch.full((len(src), 1), START)
        enc_h, h_last = model.encode(src)
        logits, _, _ = model.decode(torch.cat([start, tgt[:, :-1]], 1), h_last, enc_h)
        loss = F.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model

@torch.no_grad()
def predict(model, src):
    enc_h, s = model.encode(src)                           # decoder의 첫 메모 = context vector
    prev = torch.full((len(src), 1), START)
    words, weights = [], []
    for _ in range(src.shape[1]):
        logits, s, a = model.decode(prev, s, enc_h)
        prev = logits.argmax(-1)                           # 방금 쓴 글자가 다음 입력이 된다
        words.append(prev)
        weights.append(a)
    return torch.cat(words, 1), weights

def accuracy(model, L):
    src, tgt = make_batch(L, B=500)
    return (predict(model, src)[0] == tgt).float().mean().item()   # 글자 단위 정답률

# %%
# ============================================================
# 3. 비교: 길이가 길어지면 누가 무너지나
# ============================================================
# H = 메모장 크기 = context vector에 들어가는 숫자 개수

configs = [("attention 없음, H=64", 64, False),
           ("attention 없음, H=128 (메모장 2배)", 128, False),
           ("attention 있음, H=64", 64, True)]
lengths = list(range(2, MAX_LEN + 1, 2))
models = {}

plt.figure(figsize=(7.5, 4.5))
for name, H, use_attention in configs:
    models[name] = train(H, use_attention)
    acc = [accuracy(models[name], L) for L in lengths]
    print(f"{name:32s}", " ".join(f"{L}:{a:.0%}" for L, a in zip(lengths, acc)))
    plt.plot(lengths, acc, "o-", label=name)
plt.axhline(1 / V, ls="--", c="gray", label="찍기 (1/26)")
plt.xlabel("문자열 길이")
plt.ylabel("글자 정답률")
plt.title("벡터 하나에 다 담으면 길어질수록 무너진다")
plt.legend()
plt.tight_layout()
plt.show()

# 관찰
#   attention 없음 : 6글자까진 잘하다가 길어질수록 뚝뚝 떨어진다. 20글자면 30% 정도
#   메모장 2배     : 무너지는 지점이 뒤로 밀릴 뿐, 결국 무너진다 → 크기를 키우는 건 근본 해결이 아니다
#   attention 있음 : 메모장이 작은데도(H=64) 20글자에서 90% 이상
#
# 주의: 64칸에 20글자를 담는 게 "절대 불가능"한 건 아니다. 더 오래 학습하면 점수는 오른다.
#       다만 같은 만큼 학습했을 때 훨씬 어렵고, 길이가 늘수록 더 어려워진다는 게 핵심.

# %%
# ============================================================
# 4. attention이 실제로 어디를 보고 있나
# ============================================================
model = models["attention 있음, H=64"]
word = "transformer"
src = torch.tensor([[ord(c) - ord("a") for c in word]])
pred, weights = predict(model, src)
answer = "".join(chr(i + ord("a")) for i in pred[0].tolist())
print(word, "→", answer)

A = torch.cat(weights, 1)[0]             # (쓴 글자 수, 입력 글자 수)
plt.figure(figsize=(5.5, 5))
plt.imshow(A, cmap="Blues", vmin=0, vmax=1)
plt.xticks(range(len(word)), word)
plt.yticks(range(len(answer)), answer)
plt.xlabel("입력 글자 (어디를 보나)")
plt.ylabel("출력 글자 (위에서 아래로 씀)")
plt.title("attention weight")
plt.colorbar()
plt.tight_layout()
plt.show()

# 그림 읽는 법: 한 줄 = 글자 하나를 쓸 때 입력의 어디를 봤는지. 진할수록 많이 본 것
#   출력을 쓸수록 보는 위치가 오른쪽 끝에서 왼쪽으로 한 칸씩 이동한다.
#   "뒤집으려면 뒤에서부터 읽어라"를 아무도 안 알려줬는데 스스로 찾아낸 것!
#
# 그런데 자세히 보면 한 칸 어긋나 있다. 예) m을 쓸 때 m이 아니라 그 오른쪽 e를 본다. 왜?
#   h_j는 "j번째 글자"가 아니라 "j번째까지 읽은 뒤의 메모"라서, 바로 앞 글자 정보도 들어 있다.
#   decoder는 방금 e를 썼으니 → 입력에서 e 자리의 메모를 찾고 → "e 바로 앞은 m이었네" 하고 꺼내 쓰는 것으로 보인다.

# %%
# 결론
# - seq2seq의 병목 = 입력이 아무리 길어도 context vector 하나로 넘겨야 한다는 것
# - attention = 글자를 쓸 때마다 필요한 메모를 골라서 다시 본다. context가 매번 새로 만들어진다
# - 이 점수 → softmax → 섞기 세 줄이 Transformer의 핵심 계산과 사실상 같다
#     지금 내 상태 s = Query,  찾을 때 비교하는 h = Key,  꺼내오는 h = Value
#
# 남은 문제: 아직도 RNN이라 글자를 하나씩 순서대로 읽어야 한다 (h5를 알려면 h4가 먼저 필요) → 느리다
#   "어차피 attention으로 다 들춰볼 수 있으면 RNN은 빼도 되지 않나?" → Transformer (lab04)
