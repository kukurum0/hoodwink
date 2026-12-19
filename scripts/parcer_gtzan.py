import os
import io
import soundfile as sf
from datasets import load_dataset, Audio
from tqdm import tqdm

BASE_RAW_DIR = "../data/raw"

GENRE_TREE_MAP = {
    "jazz": ("live", "jazz"),
    "blues": ("live", "jazz/blues"),
    "metal": ("live", "rock/heavy_metal"),
    "rock": ("live", "rock"),
    "classical": ("live", "acoustic_orchestral/classical"),
    "country": ("live", "pop_folk/country"),
    "reggae": ("live", "reggae"),
    "hiphop": ("electro", "hip_hop"),
    "disco": ("electro", "electronic/disco"),
    "pop": ("electro", "pop"),
}

def download_and_sort():
    print("Загружаю Parquet-версию GTZAN (mteb/gtzan-genre) с Hugging Face...")
    ds = load_dataset("mteb/gtzan-genre", split="train")
    ds = ds.cast_column("audio", Audio(decode=False))
    
    label_names = ds.features["label"].names
    print(f"Найдено {len(ds)} треков по жанрам: {label_names}\n")

    saved_count = 0
    for idx, item in enumerate(tqdm(ds, desc="Сохранение по папкам")):
        genre_name = label_names[item["label"]]
        if genre_name not in GENRE_TREE_MAP:
            continue

        domain, sub_path = GENRE_TREE_MAP[genre_name]
        target_dir = os.path.join(BASE_RAW_DIR, domain, *sub_path.split("/"))
        os.makedirs(target_dir, exist_ok=True)

        audio_bytes = item["audio"].get("bytes")
        if not audio_bytes:
            continue

        try:
            data, sr = sf.read(io.BytesIO(audio_bytes))
            out_path = os.path.join(target_dir, f"gtzan_{genre_name}_{idx:04d}.wav")
            sf.write(out_path, data, sr)
            saved_count += 1
        except Exception as e:
            print(f"Ошибка на файле {idx}: {e}")

    print(f"\nГотово! Успешно сохранено {saved_count} треков в дерево data/raw.")

if __name__ == "__main__":
    download_and_sort()
