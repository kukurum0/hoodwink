import os
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import librosa
import numpy as np
import pandas as pd

# Настройки
PROCESSED_DIR = "../data/processed_tree"
CSV_PATH = "../data/dataset_tree.csv"
MODEL_DIR = "../models"
os.makedirs(MODEL_DIR, exist_ok=True)

BATCH_SIZE = 32   # Для большой базы 32 быстрее и стабильнее на GTX 1070
EPOCHS = 40       # Оптимально для ~1000 треков
LR = 0.001
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")


# 1. Подготовка датасета и словаря тегов
df = pd.read_csv(CSV_PATH)
all_unique_tags = sorted(list({tag for tags in df["all_tags"] for tag in tags.split(",")}))
tag_to_idx = {tag: i for i, tag in enumerate(all_unique_tags)}

with open(os.path.join(MODEL_DIR, "tags.json"), "w", encoding="utf-8") as f:
    json.dump(all_unique_tags, f, ensure_ascii=False, indent=2)

print(f"Устройство: {DEVICE} | Всего тегов ({len(all_unique_tags)}): {all_unique_tags}")

# Честное разделение по целым трекам: 15% треков каждого поджанра идут в проверку
val_tracks = []
for sub, group in df.groupby("sub_genre"):
    unique_tracks = group["track_id"].unique()
    if len(unique_tracks) > 1:
        val_count = max(1, int(len(unique_tracks) * 0.15))
        val_tracks.extend(unique_tracks[-val_count:])

train_df = df[~df["track_id"].isin(val_tracks)].reset_index(drop=True)
val_df = df[df["track_id"].isin(val_tracks)].reset_index(drop=True)
print(f"Обучающих кусков: {len(train_df)} | Проверочных кусков: {len(val_df)}")

class AudioTreeDataset(Dataset):
    def __init__(self, dataframe, is_train=False):
        self.df = dataframe
        self.is_train = is_train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        filepath = os.path.join(PROCESSED_DIR, row["file"])
        audio, sr = librosa.load(filepath, sr=22050)
        
        mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        mel_norm = (mel_db + 80.0) / 80.0

        # Лёгкая аугментация при обучении (SpecAugment), чтобы модель не зубрила треки
        if self.is_train and np.random.rand() < 0.5:
            f_mask = np.random.randint(0, 12)
            f0 = np.random.randint(0, 128 - f_mask)
            mel_norm[f0:f0 + f_mask, :] = 0.0
            
            t_mask = np.random.randint(0, 15)
            t0 = np.random.randint(0, mel_norm.shape[1] - t_mask)
            mel_norm[:, t0:t0 + t_mask] = 0.0

        tensor_x = torch.tensor(mel_norm, dtype=torch.float32).unsqueeze(0)
        
        target = torch.zeros(len(all_unique_tags), dtype=torch.float32)
        for t in row["all_tags"].split(","):
            target[tag_to_idx[t]] = 1.0
            
        return tensor_x, target

train_loader = DataLoader(AudioTreeDataset(train_df, is_train=True), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(AudioTreeDataset(val_df, is_train=False), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# 2. Архитектура сверточной нейросети (CNN) для звука
class HoodwinkAudioNet(nn.Module):
    def __init__(self, num_tags):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_tags)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

model = HoodwinkAudioNet(len(all_unique_tags)).to(DEVICE)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# 3. Цикл обучения с сохранением лучшей эпохи
best_acc = 0.0
save_path = os.path.join(MODEL_DIR, "hoodwink_v1.pth")

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_loss = 0.0
    for x, y in train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    # Проверка на отложенных треках
    model.eval()
    correct_tags, total_tags = 0, 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            preds = (torch.sigmoid(model(x)) > 0.5).float()
            correct_tags += (preds == y).sum().item()
            total_tags += y.numel()

    val_acc = (correct_tags / total_tags * 100) if total_tags > 0 else 0

    # Сохраняем модель ТОЛЬКО при новом рекорде точности
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), save_path)
        print(f"Эпоха {epoch:02d}/{EPOCHS} | Ошибка: {train_loss/len(train_loader):.4f} | Точность: {val_acc:.1f}%  --> [НОВЫЙ РЕКОРД! Сохранено]")
    elif epoch % 5 == 0 or epoch == 1:
        print(f"Эпоха {epoch:02d}/{EPOCHS} | Ошибка: {train_loss/len(train_loader):.4f} | Точность: {val_acc:.1f}%")

print(f"\nОбучение завершено! Лучшая точность на новых треках: {best_acc:.1f}% (сохранена в {save_path})")
