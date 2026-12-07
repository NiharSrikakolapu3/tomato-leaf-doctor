
from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

API="https://commons.wikimedia.org/w/api.php"
HEADERS={"User-Agent": "leaf-doctor-class-project/1.0 (student project)"}
OUT=Path(__file__).resolve().parent / "nonleaf_photos"

UNRELATED = {
    "anime": "anime style illustration",
    "manga":"manga drawing",
    "cartoon":"cartoon character drawing",
    "comic": "comic book page",
    "painting": "digital painting",
    "screenshot": "computer screenshot",
    "document": "printed text document",
    "pizza": "pizza",
    "cat": "cat portrait",
    "car": "car on a street",
    "street": "city street at night",
    "room": "living room interior",
    "keyboard": "computer keyboard",
    "poster": "movie poster",
}


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=30) as response:
        return response.read()


def search(query: str, n: int) -> list[str]:
    params = {
        "action": "query", "generator": "search", "gsrsearch": f"{query} filetype:bitmap", "gsrnamespace": 6,
        "gsrlimit": n * 4, "prop": "imageinfo", "iiprop": "url|mime", "iiurlwidth": 800, "format": "json",
    }
    data = json.loads(fetch(f"{API}?{urllib.parse.urlencode(params)}"))
    pages = sorted(data.get("query", {}).get("pages", {}).values(), key=lambda page: page.get("index", 0))
    urls = [p["imageinfo"][0]["thumburl"] for p in pages if p.get("imageinfo") and p["imageinfo"][0].get("mime") == "image/jpeg"]
    return urls[:n]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per", type=int, default=3)
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    for tag, query in UNRELATED.items():
        try:
            urls = search(query, args.per)
        except Exception as error:  
            print(f"{query}: search failed ({error})")
            continue
        for i, url in enumerate(urls):
            dest = OUT / f"unrel_{tag}_{i}.jpg"
            if dest.exists():
                continue
            try:
                dest.write_bytes(fetch(url))
            except Exception as error:  
                print(f"{dest.name}: {error}")
            time.sleep(0.5)
        print(f"{query}: {len(urls)} photos")

    print(f"nonleaf_photos now has {len(list(OUT.glob('*.jpg')))} photos")


if __name__ == "__main__":
    main()