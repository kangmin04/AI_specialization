import kagglehub
import torch 
import pandas as pd
import os
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from torchvision import transforms
from sklearn.model_selection import train_test_split

path = kagglehub.dataset_download("roshan81/ageutk")
# print(torch.backends.mps.is_available())

data_path  = os.path.join(path, 'ageutk_full.csv')
df = pd.read_csv(data_path)
# print(df.head())
# print(df.shape)

df_sub = df[(df["age"] >= 20) & (df["age"] <= 49)].reset_index(drop=True)
# print(df_sub["gender"].value_counts())
# print(df_sub.head())

img_dir = os.path.join(path, "UTKFace", "UTKFace", "UTKFace")
# print(os.path.exists(os.path.join(img_dir, df_sub.iloc[0]["files"]))) 

class FaceDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index] #index번째 행 가져옴
        img = Image.open(os.path.join(self.img_dir, row["files"])).convert("RGB")
        label = torch.tensor(row["gender"], dtype = torch.float32)
        return self.transform(img), label
    
tf = transforms.Compose([
    transforms.Resize((64, 64)),  # 200x200 -> 64x64 (학습 속도)
    transforms.ToTensor(),        # [0,255] HxWxC -> [0,1] CxHxW
])

ds = FaceDataset(df_sub, img_dir, tf)
print("ds len ; ", len(ds)) #이때 __len__호출
img, label = ds[0] #이때 _getitem__ 호출 (idx번째 입력,정답 한 쌍 반환)
print(img.shape, label)

fig, axes = plt.subplots(1, 5, figsize=(12, 3))
for i, ax in enumerate(axes):
    img, label = ds[i] # 이 한장에 대해서만 transform 일어남 
    ax.imshow(img.permute(1, 2, 0))  # CxHxW -> HxWxC (imshow 형식)
    ax.set_title(f"{'F' if label == 1 else 'M'} / {df_sub.iloc[i]['age']}")
    ax.axis("off")
plt.tight_layout()
plt.show()

train_df, val_df = train_test_split(
    df_sub, test_size=0.3, 
    stratify=df_sub["gender"], random_state=1
)

train_df = train_df.reset_index(drop = True)
val_df = val_df.reset_index(drop = True)
print(len(train_df), len(val_df)) 
print(train_df["gender"].mean(), val_df["gender"].mean())

train_tf = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3),
])
val_tf = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3),
])

train_loader = DataLoader(FaceDataset(train_df.reset_index(drop=True), train_tf), batch_size=64, shuffle=True)
val_loader = DataLoader(FaceDataset(val_df.reset_index(drop=True), val_tf), batch_size=64)