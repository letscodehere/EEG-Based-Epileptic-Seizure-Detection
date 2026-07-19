"""
Fallback dataset download that requires NO Kaggle account or API credentials.
Fetches the identical Epileptic Seizure Recognition dataset (Andrzejak et al.,
2001; UCI ML Repository #388 / Kaggle "Epileptic Seizure Recognition") from
its public GitHub mirror.

Verified against the Kaggle/UCI listing: 11,500 rows x 179 columns
(178 EEG samples + label column `y`, values 1-5, 2,300 rows per class).

Usage:
  python3 download_dataset_github_mirror.py
"""
import os
import urllib.request

URL = "https://raw.githubusercontent.com/QiuyiWu/Epileptic-Seizure-Recognition-Data/master/A%26B%26C%26D%26E.csv"
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
OUT_PATH = os.path.join(OUT_DIR, "dataset.csv")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Downloading dataset from {URL} ...")
    urllib.request.urlretrieve(URL, OUT_PATH)

    # Quick sanity check
    import csv
    with open(OUT_PATH) as f:
        reader = csv.reader(f)
        header = next(reader)
        n_rows = sum(1 for _ in reader)
    assert len(header) == 180, f"Expected 180 columns (index + 178 features + label), got {len(header)}"
    assert n_rows == 11500, f"Expected 11500 rows, got {n_rows}"
    print(f"Verified: {n_rows} rows x {len(header)} columns.")
    print("Done. Dataset saved to:", OUT_PATH)


if __name__ == "__main__":
    main()
