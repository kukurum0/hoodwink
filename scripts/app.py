import os
import json
import torch
import torch.nn as nn
import librosa
import numpy as np
import gradio as gr

MODEL_PATH = "../models/hoodwink_v1.pth"
TAGS_PATH = "../models/tags.json"
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")


# 1. Загружаем словарь тегов
with open(TAGS_PATH, "r", encoding="utf-8") as f:
    all_tags = json.load(f)

# 2. Архитектура нейросети (та же, что при обучении)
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

# 3. Загружаем веса модели на видеокарту
model = HoodwinkAudioNet(len(all_tags)).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
model.eval()

def analyze_audio(audio_path):
    if audio_path is None:
        return {}, "Загрузи аудиофайл для анализа."

    audio, sr = librosa.load(audio_path, sr=22050, mono=True)
    chunk_samples = int(22050 * 4.0)

    chunks_tensors = []
    # Если трек короче 4 секунд, дополняем тишиной до 4 сек
    if len(audio) < chunk_samples:
        audio = np.pad(audio, (0, chunk_samples - len(audio)))

    for start in range(0, len(audio) - chunk_samples + 1, chunk_samples):
        chunk = audio[start:start + chunk_samples]
        if np.max(np.abs(chunk)) < 0.02 and len(chunks_tensors) > 0:
            continue
        mel = librosa.feature.melspectrogram(y=chunk, sr=sr, n_mels=128)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        mel_norm = (mel_db + 80.0) / 80.0
        chunks_tensors.append(torch.tensor(mel_norm, dtype=torch.float32).unsqueeze(0))

    if not chunks_tensors:
        return {}, "Слишком тихий сигнал — модель ничего не услышала."

    batch = torch.stack(chunks_tensors).to(DEVICE)
    with torch.no_grad():
        logits = model(batch)
        probs = torch.sigmoid(logits).mean(dim=0).cpu().numpy()

    # Формируем словарь {тег: вероятность} для красивых полосок в Gradio
    tag_scores = {tag: float(prob) for tag, prob in zip(all_tags, probs)}
    
    # Формируем текстовую сводку
    active_tags = [f"{tag} ({prob*100:.0f}%)" for tag, prob in sorted(tag_scores.items(), key=lambda x: x[1], reverse=True) if prob > 0.5]
    summary = (
        f"Проанализировано фрагментов: {len(chunks_tensors)} (Устройство: {str(DEVICE).upper()})\n"
        f"Уверенные теги (>50%): {', '.join(active_tags) if active_tags else 'нет четкого совпадения'}"
    )
    return tag_scores, summary

# 4. Сборка веб-интерфейса
demo = gr.Interface(
    fn=analyze_audio,
    inputs=gr.Audio(type="filepath", label="Загрузи трек или фрагмент (.mp3, .wav, .flac)"),
    outputs=[
        gr.Label(num_top_classes=len(all_tags), label="Вероятности тегов (Дерево жанров)"),
        gr.Textbox(label="Техническая сводка hoodwink", lines=3)
    ],
    title="🎧 hoodwink v0.1 — Аудио-анализатор",
    description="Перетащи любой трек, чтобы проверить, как нейросеть определяет природу звука (live/electro) и жанр.",
    theme=gr.themes.Soft()
)

if __name__ == "__main__":
    demo.launch(inbrowser=True)
