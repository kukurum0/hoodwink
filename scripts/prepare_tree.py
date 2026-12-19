import os
import librosa
import soundfile as sf
import numpy as np
import pandas as pd
from tqdm import tqdm

RAW_DIR = "../data/raw"
PROCESSED_DIR = "../data/processed_tree"
CSV_PATH = "../data/dataset_tree.csv"

SAMPLE_RATE = 22050
CHUNK_DURATION = 4.0
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_DURATION)

os.makedirs(PROCESSED_DIR, exist_ok=True)
records = []
idx = 0

for root, dirs, files in os.walk(RAW_DIR):
    audio_files = [f for f in files if f.lower().endswith((".mp3", ".wav", ".flac", ".ogg"))]
    if not audio_files:
        continue

    rel_path = os.path.relpath(root, RAW_DIR)
    if rel_path == ".":
        continue
    tags = rel_path.split(os.sep)

    domain = tags[0] if len(tags) > 0 else "unknown"      # live / electro
    macro_genre = tags[1] if len(tags) > 1 else domain    # rock / jazz / bass_music
    sub_genre = tags[2] if len(tags) > 2 else macro_genre # heavy_metal / dubstep

    for filename in tqdm(audio_files, desc=f"Обработка {'/'.join(tags)}"):
        filepath = os.path.join(root, filename)
        try:
            audio, _ = librosa.load(filepath, sr=SAMPLE_RATE, mono=True)
        except Exception as e:
            print(f"Ошибка чтения {filename}: {e}")
            continue

        for start in range(0, len(audio) - CHUNK_SAMPLES, CHUNK_SAMPLES):
            chunk = audio[start:start + CHUNK_SAMPLES]
            if np.max(np.abs(chunk)) < 0.05:
                continue

            out_name = f"chunk_{idx}.wav"
            sf.write(os.path.join(PROCESSED_DIR, out_name), chunk, SAMPLE_RATE)

            records.append({
                "file": out_name,
                "track_id": f"{sub_genre}_{filename}",
                "domain": domain,
                "macro_genre": macro_genre,
                "sub_genre": sub_genre,
                "all_tags": ",".join(dict.fromkeys(tags))
            })
            idx += 1

df = pd.DataFrame(records)
df.to_csv(CSV_PATH, index=False, encoding="utf-8")
print(f"\nГотово! Нарезано {len(df)} фрагментов.")
if len(df) > 0:
    print(df.groupby(["domain", "macro_genre", "sub_genre"]).size())
