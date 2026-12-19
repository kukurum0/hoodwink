import os
import json
import asyncio
import torch
import torch.nn as nn
import librosa
import numpy as np
import gradio as gr
from shazamio import Shazam
import lyricsgenius
import requests
from bs4 import BeautifulSoup

MODEL_PATH = "../models/hoodwink_v1.pth"
TAGS_PATH = "../models/tags.json"

# Вставь сюда свой токен с https://genius.com (или оставь пустым "")
GENIUS_WORKER_URL = "https://hoodwink-api.crip456345.workers.dev/"

# Кроссплатформенный выбор устройства (NVIDIA CUDA / Mac Apple Silicon MPS / CPU)
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

# 1. Загружаем словарь тегов
with open(TAGS_PATH, "r", encoding="utf-8") as f:
    all_tags = json.load(f)

# 2. Архитектура нейросети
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

model = HoodwinkAudioNet(len(all_tags)).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
model.eval()

# 3. Определение BPM и тональности (Key) по гармонической составляющей
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# Классические тональные профили Крумхансла-Шмуклера
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

def detect_bpm_and_key(audio, sr):
    # Разделяем гармонику и перкуссию для максимально точного анализа
    y_harmonic, y_percussive = librosa.effects.hpss(audio)
    
    # Темп (BPM) считаем по перкуссии
    tempo, _ = librosa.beat.beat_track(y=y_percussive, sr=sr)
    bpm = float(tempo[0]) if isinstance(tempo, (np.ndarray, list)) else float(tempo)

    # Тональность считаем по хромаграмме (CQT) гармонической части
    chroma = librosa.feature.chroma_cqt(y=y_harmonic, sr=sr)
    chroma_sum = np.sum(chroma, axis=1)

    best_score = -1.0
    best_key = "Не определена"

    for i in range(12):
        maj_corr = np.corrcoef(chroma_sum, np.roll(MAJOR_PROFILE, i))[0, 1]
        min_corr = np.corrcoef(chroma_sum, np.roll(MINOR_PROFILE, i))[0, 1]
        if maj_corr > best_score:
            best_score = maj_corr
            best_key = f"{NOTE_NAMES[i]} Major (мажор)"
        if min_corr > best_score:
            best_score = min_corr
            best_key = f"{NOTE_NAMES[i]} Minor (минор)"

    return round(bpm, 1), best_key

# 4. Распознавание трека через Shazam + Genius
def fetch_genius_via_worker(title, artist):
    """Запрашивает метаданные через твой Cloudflare Worker и забирает текст песни"""
    if not GENIUS_WORKER_URL:
        return None, "Укажи GENIUS_WORKER_URL в scripts/app.py"

    query = f"{artist} {title}"
    resp = requests.get(GENIUS_WORKER_URL, params={"q": query}, timeout=15)
    if resp.status_code != 200:
        return None, f"Ошибка прокси Genius ({resp.status_code})"

    data = resp.json()
    if not data.get("found"):
        return None, "Трек не найден на Genius."

    song_url = data.get("url")
    release_date = data.get("release_date")
    found_title = data.get("title", title)
    found_artist = data.get("artist", artist)

    # 1. Пробуем забрать чистый текст через открытый API LRCLIB (без блокировок Cloudflare)
    lyrics = ""
    try:
        lrc_resp = requests.get(
            "https://lrclib.net",
            params={"artist_name": found_artist, "track_name": found_title},
            timeout=10
        )
        if lrc_resp.status_code == 200:
            lrc_data = lrc_resp.json()
            lyrics = lrc_data.get("plainLyrics") or ""
    except Exception:
        pass

    # 2. Если в LRCLIB нет (например, свежий андеграунд), пробуем парсить страницу Genius
    if not lyrics and song_url:
        try:
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
                "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7"
            }
            page = requests.get(song_url, headers=headers, timeout=15)
            if page.status_code == 200:
                soup = BeautifulSoup(page.text, "html.parser")
                containers = soup.find_all("div", attrs={"data-lyrics-container": "true"})
                if containers:
                    lyrics = "\n".join(c.get_text(separator="\n") for c in containers)
                                    # Отрезаем техническую шапку Genius до начала самого текста (первой скобки '[' или 'Lyrics')
                if "[" in lyrics:
                    lyrics = lyrics[lyrics.index("["):]
                elif "Lyrics\n" in lyrics:
                    lyrics = lyrics.split("Lyrics\n", 1)[1]

            else:
                lyrics = f"Genius заблокировал прямое чтение HTML (код {page.status_code}), смотри текст по ссылке выше."
        except Exception as e:
            lyrics = f"Не удалось загрузить страницу Genius: {e}"

    if not lyrics:
        lyrics = "Текст песни отсутствует (возможно, это инструментал или свежий анрелиз)."

    return {"url": song_url, "release_date": release_date}, lyrics


async def recognize_shazam_genius(audio_path):
    shazam = Shazam()
    try:
        out = await shazam.recognize(audio_path)
    except Exception as e:
        return f"Ошибка подключения к Shazam: {e}", ""

    track = out.get("track")
    if not track:
        return "🔍 Shazam: Трек не найден в базе (оригинальный бит / анрелиз).", ""

    artist = track.get("subtitle", "Неизвестный артист")
    title = track.get("title", "Без названия")
    shazam_genre = track.get("genres", {}).get("primary", "Не указан")
    
    info_lines = [
        f"🎵 Трек: {artist} — {title}",
        f"🏷 Жанр (Shazam): {shazam_genre}"
    ]

    for section in track.get("sections", []):
        if section.get("type") == "SONG":
            for meta in section.get("metadata", []):
                if meta.get("title") in ["Label", "Released"]:
                    info_lines.append(f"💿 {meta.get('title')}: {meta.get('text')}")

    try:
        meta_genius, lyrics_text = await asyncio.to_thread(fetch_genius_via_worker, title, artist)
        if meta_genius:
            if meta_genius.get("release_date"):
                info_lines.append(f"📅 Релиз (Genius): {meta_genius['release_date']}")
            if meta_genius.get("url"):
                info_lines.append(f"🔗 Genius: {meta_genius['url']}")
    except Exception as e:
        lyrics_text = f"Ошибка при обращении к воркеру Genius: {e}"

    return "\n".join(info_lines), lyrics_text

# 5. Главная функция анализа для Gradio
async def analyze_audio(audio_path):
    if audio_path is None:
        return {}, "Загрузи аудиофайл для анализа.", "", ""

    audio, sr = librosa.load(audio_path, sr=22050, mono=True)
    chunk_samples = int(22050 * 4.0)

    # Считаем BPM и тональность (берём первые 60 секунд для высокой скорости)
    bpm, key = await asyncio.to_thread(detect_bpm_and_key, audio[:sr * 60], sr)

    # Нарезаем куски для нейросети hoodwink
    chunks_tensors = []
    audio_padded = np.pad(audio, (0, max(0, chunk_samples - len(audio))))
    for start in range(0, len(audio_padded) - chunk_samples + 1, chunk_samples):
        chunk = audio_padded[start:start + chunk_samples]
        if np.max(np.abs(chunk)) < 0.02 and len(chunks_tensors) > 0:
            continue
        mel = librosa.feature.melspectrogram(y=chunk, sr=sr, n_mels=128)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        mel_norm = (mel_db + 80.0) / 80.0
        chunks_tensors.append(torch.tensor(mel_norm, dtype=torch.float32).unsqueeze(0))

    if not chunks_tensors:
        return {}, "Слишком тихий сигнал — модель ничего не услышала.", "", ""

    batch = torch.stack(chunks_tensors).to(DEVICE)
    with torch.no_grad():
        logits = model(batch)
        probs = torch.sigmoid(logits).mean(dim=0).cpu().numpy()

    tag_scores = {tag: float(prob) for tag, prob in zip(all_tags, probs)}
    active_tags = [
        f"{tag} ({prob*100:.0f}%)"
        for tag, prob in sorted(tag_scores.items(), key=lambda x: x[1], reverse=True)
        if prob > 0.5
    ]

    summary = (
        f"⏱ Темп: ~{bpm} BPM  |  🎼 Тональность: {key}\n"
        f"🧠 Нейросеть ({str(DEVICE).upper()}, {len(chunks_tensors)} фрагм.): "
        f"{', '.join(active_tags) if active_tags else 'нет тегов >50%'}"
    )

    # Параллельно стучимся в Shazam и Genius
    shazam_info, lyrics = await recognize_shazam_genius(audio_path)

    return tag_scores, summary, shazam_info, lyrics

# 6. Веб-интерфейс
demo = gr.Interface(
    fn=analyze_audio,
    inputs=gr.Audio(type="filepath", label="Загрузи трек или свой бит (.mp3, .wav, .flac)"),
    outputs=[
        gr.Label(num_top_classes=len(all_tags), label="Вероятности тегов (Нейросеть hoodwink)"),
        gr.Textbox(label="Музыкальный анализ (BPM, Тональность и вердикт нейросети)", lines=3),
        gr.Textbox(label="Shazam + Метаданные", lines=4),
        gr.Textbox(label="Текст песни и сводка", lines=8)
    ],
    title="🎧 hoodwink v0.2",
    description="Определяет природу звука, жанры, темп (BPM), тональность, а также ищет трек в Shazam и подтягивает текст с Genius.",
    theme=gr.themes.Soft()
)

if __name__ == "__main__":
    demo.launch(inbrowser=True)
