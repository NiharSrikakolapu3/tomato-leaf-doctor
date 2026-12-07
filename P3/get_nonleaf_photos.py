import argparse
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent / "nonleaf_photos"

parser=argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=30)
args=parser.parse_args()

OUT.mkdir(exist_ok=True)
for i in range(args.n):
    dest = OUT / f"scene_{i:02d}.jpg"
    if dest.exists():
        continue
    try:
        with urllib.request.urlopen(f"https://picsum.photos/seed/nonleaf{i}/800/600", timeout=30) as r:
            dest.write_bytes(r.read())
    except Exception as error:
        print(f"scene_{i:02d} failed: {error}")
print(f"{len(list(OUT.glob('*.jpg')))} photos in {OUT}")
