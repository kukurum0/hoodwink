import os
import re
import time
import zipfile
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin

URL = "https://cambridge-mt.com/ms3/mtk/"
BASE_RAW_DIR = "../data/raw"

DOWNLOAD_MODE = "mp3" # "mp3" или "excerpt_zip"
MAX_PER_GENRE = 10
DELAY_SEC = 1.0

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36"
}

# Словарь нормализации длинных заголовков в чистые ветки дерева
GENRE_RULES = [
    # Электроника (electro)
    (["dubstep", "dnb", "drum", "bass"], ("electro", "bass_music")),
    (["electronica", "dance", "edm", "techno", "house", "synth"], ("electro", "electronic")),
    (["hip-hop", "hip hop", "rap", "trap"], ("electro", "hip_hop")),
    (["ambient", "experimental", "soundtrack"], ("electro", "ambient")),
    
    # Живая музыка (live)
    (["heavy", "metal", "hardcore", "punk"], ("live", "rock/heavy_metal")),
    (["rock", "indie", "alt", "grunge"], ("live", "rock")),
    (["jazz", "blues", "swing", "funk", "soul"], ("live", "jazz")),
    (["pop", "singer", "songwriter", "folk", "country"], ("live", "pop_folk")),
    (["orchestral", "classical", "acoustic", "world"], ("live", "acoustic_orchestral")),
]

def parse_heading_to_tree(raw_heading):
    """Превращает длинный заголовок в чистый путь папки + список всех тегов из заголовка"""
    clean = raw_heading.lower()
    
    # Разбиваем заголовок по слэшам и запятым, чтобы вытащить все поджанры (например: dubstep/dnb -> ['dubstep', 'dnb'])
    parts = [re.sub(r"[^a-z0-9]+", "_", p).strip("_") for p in re.split(r"[/,&|]+", clean)]
    extra_tags = [p for p in parts if p and len(p) > 2]

    # Ищем совпадение по правилам
    for keywords, (domain, sub_path) in GENRE_RULES:
        if any(kw in clean for kw in keywords):
            # Собираем все теги: ветка дерева + отдельные слова из слэша
            tree_tags = [domain] + sub_path.split("/")
            all_tags = list(dict.fromkeys(tree_tags + extra_tags))
            full_dir = os.path.join(BASE_RAW_DIR, domain, *sub_path.split("/"))
            return full_dir, f"{domain}/{sub_path}", all_tags

    # Если встретился совсем незнакомый заголовок — берем только первое слово до слэша
    first_word = extra_tags[0] if extra_tags else "misc"
    full_dir = os.path.join(BASE_RAW_DIR, "live", first_word)
    return full_dir, f"live/{first_word}", ["live"] + extra_tags

def download_file(file_url, dest_path):
    if os.path.exists(dest_path):
        print(f"  [Пропуск] Уже есть: {os.path.basename(dest_path)}")
        return False

    try:
        with requests.get(file_url, headers=HEADERS, stream=True, timeout=30) as r:
            r.raise_for_status()
            with open(dest_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
        print(f"  [Скачано] {os.path.basename(dest_path)}")
        return True
    except Exception as e:
        print(f"  [Ошибка] {file_url}: {e}")
        if os.path.exists(dest_path):
            os.remove(dest_path)
        return False

def run_parser():
    print(f"Загружаю каталог {URL} ...")
    resp = requests.get(URL, headers=HEADERS, timeout=(15, 60))
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    current_genre_title = "uncategorized"
    downloaded_counts = {}

    for tag in soup.find_all(["h2", "h3", "h4", "a"]):
        if tag.name in ["h2", "h3", "h4"]:
            text = tag.get_text(" ", strip=True)
            if text and len(text) < 80 and not any(skip in text.lower() for skip in ["mixing secrets", "download library", "contents", "faq", "search"]):
                current_genre_title = text
                continue

        if tag.name == "a" and tag.has_attr("href"):
            href = tag["href"]
            full_url = urljoin(URL, href)
            link_text = tag.get_text(" ", strip=True).lower()

            is_target = False
            if DOWNLOAD_MODE == "mp3" and href.lower().endswith(".mp3"):
                is_target = True
            elif DOWNLOAD_MODE == "excerpt_zip" and href.lower().endswith(".zip") and ("excerpt" in href.lower() or "excerpt" in link_text):
                is_target = True

            if not is_target:
                continue

            target_dir, tree_label, all_tags = parse_heading_to_tree(current_genre_title)
            count = downloaded_counts.get(tree_label, 0)

            if MAX_PER_GENRE is not None and count >= MAX_PER_GENRE:
                continue

            os.makedirs(target_dir, exist_ok=True)
            filename = os.path.basename(href.split("?")[0])
            dest_path = os.path.join(target_dir, filename)

            print(f"\nРаздел '{current_genre_title}' -> [{tree_label}] | Теги: {all_tags}")
            success = download_file(full_url, dest_path)

            if success:
                downloaded_counts[tree_label] = count + 1
                # Сохраняем рядом с треком файл .tags, чтобы prepare_tree.py знал все теги из слэша
                with open(dest_path + ".tags", "w", encoding="utf-8") as tf:
                    tf.write(",".join(all_tags))

                if dest_path.endswith(".zip"):
                    extract_folder = os.path.join(target_dir, filename[:-4])
                    try:
                        with zipfile.ZipFile(dest_path, "r") as zf:
                            zf.extractall(extract_folder)
                        os.remove(dest_path)
                    except Exception as e:
                        print(f"  [Ошибка распаковки] {filename}: {e}")

                time.sleep(DELAY_SEC)

    print("\n--- Итоги скачивания ---")
    for genre, total in downloaded_counts.items():
        print(f"  {genre}: {total} файлов")

if __name__ == "__main__":
    run_parser()
