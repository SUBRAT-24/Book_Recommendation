"""
Download Goodbooks-10k dataset from official GitHub repository into data/raw/.
"""
import os
import urllib.request
import sys

BASE_URL = "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master"
FILES = [
    "books.csv",
    "ratings.csv",
    "book_tags.csv",
    "tags.csv",
    "to_read.csv"
]
TARGET_DIR = os.path.join("data", "raw")

def download_dataset():
    os.makedirs(TARGET_DIR, exist_ok=True)
    print(f"Checking and downloading Goodbooks-10k files to {TARGET_DIR}...")
    
    for filename in FILES:
        target_path = os.path.join(TARGET_DIR, filename)
        if os.path.exists(target_path) and os.path.getsize(target_path) > 1000:
            print(f"[OK] {filename} already exists ({os.path.getsize(target_path):,} bytes).")
            continue
            
        url = f"{BASE_URL}/{filename}"
        print(f"Downloading {filename} from {url}...")
        try:
            urllib.request.urlretrieve(url, target_path)
            print(f"[Downloaded] {filename} ({os.path.getsize(target_path):,} bytes).")
        except Exception as e:
            print(f"[Error] Failed to download {filename}: {e}", file=sys.stderr)
            raise e

    print("All Goodbooks-10k raw files are ready in data/raw/!")

if __name__ == "__main__":
    download_dataset()

