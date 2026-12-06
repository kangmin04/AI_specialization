import os
import kagglehub
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
torch.manual_seed(42)

path = kagglehub.dataset_download("roshan81/ageutk")
df = pd.read_csv(os.path.join(path, "ageutk_full.csv"))
df = df[(df["age"] >= 20) & (df["age"] <= 49)].reset_index(drop=True)
img_dir = os.path.join(path, "UTKFace", "UTKFace", "UTKFace")


class FaceDataset(Dataset):
    def __init__(self, df, transform):
        self.df = df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(os.path.join(img_dir, row["files"])).convert("RGB") # unify input tensor into 3 channel 
        label = torch.tensor(row["gender"], dtype=torch.float32)  # 0=MALE, 1=F
        return self.transform(img), label


train_df, val_df = train_test_split(df, test_size=0.3, stratify=df["gender"], random_state=1)
# stratify : maintain M/F ratio equal to original dataset! 

train_tf = transforms.Compose([
    transforms.Resize((64, 64)), # to decrease computation 
    transforms.RandomHorizontalFlip(), # reduce overfitting. (it's sort of data augmentation. -> flip pic by 50% of chance)
    transforms.ToTensor(), # PIL Image to Tensor 
    transforms.Normalize([0.5] * 3, [0.5] * 3), # (( RGB 3 Channel ) - 0.5 ) / 0.5
])

# in validation set, it doesnt have RandomHorizontalFlip!! Bc val must be evaluated from its original data. NOT AUGMENTED DATA!! 
val_tf = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3),
])

#batch_size : num of samples used to update weights 
train_loader = DataLoader(FaceDataset(train_df.reset_index(drop=True), train_tf), batch_size=64, shuffle=True)
val_loader = DataLoader(FaceDataset(val_df.reset_index(drop=True), val_tf), batch_size=64)


# (3,64,64) -> (32,32,32) -> (64,16,16) -> (128,8,8) -> FC -> 1
def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1),
        nn.BatchNorm2d(c_out), # normalize by current batch's mean and std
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
    nn.Linear(128, 1), # output is logit z (one!) 
)
#RUN on Mac
device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
criterion = nn.BCEWithLogitsLoss() # BinaryCrossEntropy WithLogits (compute sigmoid and binarycrossentropy within this function -> Dont have to use sigmoid at end)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3) #Learning Rate : 0.001

def run_epoch(loader, train):
    model.train() if train else model.eval()
    # train(dropout 50%) VS eval (No Dropout. USE EVERY DATA)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x).squeeze(1) # turn into (64, )
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad() # set previous computed gradient into 0 
                # bc pytorch accumulates its weight -> MUST DELETE PREVIOUS WEIGHT
                loss.backward()
                optimizer.step() # update weights using gradients (Gradient Descent)
            total_loss += loss.item() * len(y)
            correct += ((logits > 0).float() == y).sum().item()  # logit>0 <=> sigmoid>0.5
            n += len(y)
    return total_loss / n, correct / n

EPOCHS = 16
hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
best_val_loss = float("inf")
for epoch in range(EPOCHS):
    tl, ta = run_epoch(train_loader, train=True)
    vl, va = run_epoch(val_loader, train=False)
    for k, v in zip(hist, [tl, vl, ta, va]):
        hist[k].append(v)
    print(f"[{epoch+1}/{EPOCHS}] train loss {tl:.4f} acc {ta:.4f} | val loss {vl:.4f} acc {va:.4f}")
    if vl < best_val_loss:
        best_val_loss = vl
        torch.save(model.state_dict(), "gender_cnn.pth")
        print(f"  -> best model saved (epoch {epoch+1})")
# torch.save(model.state_dict(), "gender_cnn.pth")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(hist["train_loss"], label="train")
ax1.plot(hist["val_loss"], label="val")
ax1.set_title("Loss"); ax1.set_xlabel("epoch"); ax1.legend()
ax2.plot(hist["train_acc"], label="train")
ax2.plot(hist["val_acc"], label="val")
ax2.set_title("Accuracy"); ax2.set_xlabel("epoch"); ax2.legend()
plt.savefig("result.png")
plt.show()



# MY_FACE = "/Users/kangmin/Desktop/personal-study/AI/assignments/my_face.jpg"  
# if os.path.exists(MY_FACE):
#     model.eval()
#     x = val_tf(Image.open(MY_FACE).convert("RGB")).unsqueeze(0).to(device)
#     with torch.no_grad():
#         p_female = torch.sigmoid(model(x)).item()
#     gender = "여" if p_female >= 0.5 else "남"
#     prob = p_female if gender == "여" else 1 - p_female
#     print(f"예측 성별: {gender} / 확률: {prob:.4f}")