"""Download the official SRD 5.2.1 PDF and check it is the expected file.

Run from the project folder with:  python -m scripts.download_srd
"""
import hashlib
import urllib.request
from pathlib import Path

URL = "https://media.dndbeyond.com/compendium-images/srd/5.2/SRD_CC_v5.2.1.pdf"
# The checksum of the official file, so a changed or broken download is caught
SHA256 = "8974902d109d6e63672d7c490bde9ccf052410503d9cfa768237154fbc5e3d87"
PDF_PATH = Path("data/srd/SRD_CC_v5.2.1.pdf")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    PDF_PATH.parent.mkdir(parents=True, exist_ok=True)
    if PDF_PATH.exists() and sha256(PDF_PATH) == SHA256:
        print(f"Already downloaded: {PDF_PATH}")
        return

    print(f"Downloading {URL} ...")
    urllib.request.urlretrieve(URL, PDF_PATH)

    actual = sha256(PDF_PATH)
    if actual != SHA256:
        raise SystemExit(f"Checksum mismatch: got {actual}, expected {SHA256}")
    print(f"Saved and verified: {PDF_PATH}")


if __name__ == "__main__":
    main()
