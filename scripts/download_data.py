"""Download CIC-MalMem-2022 and verify its checksum.

The dataset is published by the Canadian Institute for Cybersecurity (University
of New Brunswick): https://www.unb.ca/cic/datasets/malmem-2022.html
The official site serves the file through a registration form, so this script
fetches a public mirror and checks it against the SHA-256 registered for this
project. If you download the file from the official site instead, place it at
data/MalMem2022.csv; the loader verifies the same checksum.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/bvk/CIC-MalMem-2022/resolve/main/MalMem2022.csv"
SHA256 = "cc7a637a174ffe797e0af0375bce3c09561f0dc8b8115c0a6292718034f5012a"
DEST = Path("data/MalMem2022.csv")


def main():
    DEST.parent.mkdir(exist_ok=True)
    if not DEST.exists():
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, DEST)
    digest = hashlib.sha256(DEST.read_bytes()).hexdigest()
    if digest != SHA256:
        sys.exit(f"checksum mismatch for {DEST}: {digest}")
    print(f"{DEST} ok ({DEST.stat().st_size:,} bytes, sha256 {digest})")


if __name__ == "__main__":
    main()
