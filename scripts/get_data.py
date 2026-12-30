"""Download the UCI AI4I 2020 dataset and check it.

    python -m scripts.get_data
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

from src.prep import sha256_file

URL = ("https://archive.ics.uci.edu/static/public/601/"
       "ai4i+2020+predictive+maintenance+dataset.zip")
SHA256 = "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"
TARGET = Path("data/ai4i2020.csv")


def main():
    if not TARGET.exists():
        print("Downloading the dataset from UCI ...")
        with urllib.request.urlopen(URL, timeout=60) as reply:
            archive = zipfile.ZipFile(io.BytesIO(reply.read()))
        name = next(n for n in archive.namelist() if n.endswith("ai4i2020.csv"))
        TARGET.parent.mkdir(exist_ok=True)
        TARGET.write_bytes(archive.read(name))
    found = sha256_file(TARGET)
    print(f"{TARGET}: SHA-256 {found}")
    if found != SHA256:
        sys.exit("The checksum is different from the version used in this project.")
    print("The checksum matches.")


if __name__ == "__main__":
    main()
