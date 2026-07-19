"""
Downloads the Epileptic Seizure Recognition dataset directly from Kaggle
using the official Kaggle API.

Setup (one-time):
  1. Create a free Kaggle account: https://www.kaggle.com
  2. Go to https://www.kaggle.com/settings/account -> "Create New Token".
     This downloads a `kaggle.json` file containing your API credentials.
  3. Place it at ~/.kaggle/kaggle.json (Linux/Mac) or
     C:\\Users\\<user>\\.kaggle\\kaggle.json (Windows), and set permissions:
       chmod 600 ~/.kaggle/kaggle.json
  4. pip install kaggle

Usage:
  python3 download_dataset_kaggle.py
"""
import os
import subprocess
import sys
import zipfile

DATASET = "harunshimanto/epileptic-seizure-recognition"
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    try:
        import kaggle  # noqa: F401
    except ImportError:
        print("Installing the `kaggle` package...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "kaggle"])

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    print(f"Downloading '{DATASET}' from Kaggle to {OUT_DIR} ...")
    api.dataset_download_files(DATASET, path=OUT_DIR, unzip=True)

    # Normalize filename to dataset.csv (Kaggle's internal filename varies by mirror)
    for fname in os.listdir(OUT_DIR):
        if fname.lower().endswith(".csv") and fname != "dataset.csv":
            src = os.path.join(OUT_DIR, fname)
            dst = os.path.join(OUT_DIR, "dataset.csv")
            os.rename(src, dst)
            print(f"Renamed {fname} -> dataset.csv")
            break

    print("Done. Dataset saved to:", os.path.join(OUT_DIR, "dataset.csv"))


if __name__ == "__main__":
    main()
