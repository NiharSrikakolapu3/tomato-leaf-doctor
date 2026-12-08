from __future__ import annotations

import argparse,json,time
import urllib.parse
import urllib.request
from pathlib import Path

wikiApi="https://commons.wikimedia.org/w/api.php"
wikiHeaders={"User-Agent":"leaf-doctor-class-project/1.0 (student project)"}
outDir=Path(__file__).resolve().parent/"nonleaf_photos"

unrelatedQueries={
    "anime":"anime style illustration",
    "manga":"manga drawing",
    "cartoon":"cartoon character drawing",
    "comic":"comic book page",
    "painting":"digital painting",
    "screenshot":"computer screenshot",
    "document":"printed text document",
    "pizza":"pizza",
    "cat":"cat portrait",
    "car":"car on a street",
    "street":"city street at night",
    "room":"living room interior",
    "keyboard":"computer keyboard",
    "poster":"movie poster",
}


def fetchBytes(url:str)->bytes:
    req=urllib.request.Request(url,headers=wikiHeaders)
    with urllib.request.urlopen(req,timeout=30) as resp:
        return resp.read()


def searchCommons(query:str,limit:int)->list[str]:
    # commons sometimes returns fewer jpegs than requested so grab extra first
    params={
        "action":"query","generator":"search","gsrsearch":f"{query} filetype:bitmap","gsrnamespace":6,
        "gsrlimit":limit*4,"prop":"imageinfo","iiprop":"url|mime","iiurlwidth":800,"format":"json",
    }
    payload=json.loads(fetchBytes(f"{wikiApi}?{urllib.parse.urlencode(params)}"))
    pages=sorted(payload.get("query",{}).get("pages",{}).values(),key=lambda page:page.get("index",0))
    urls=[p["imageinfo"][0]["thumburl"] for p in pages if p.get("imageinfo") and p["imageinfo"][0].get("mime")=="image/jpeg"]
    return urls[:limit]


def main()->None:
    ap=argparse.ArgumentParser()
    ap.add_argument("--per",type=int,default=3)
    args=ap.parse_args()

    outDir.mkdir(exist_ok=True)
    for tag,query in unrelatedQueries.items():
        try:
            urls=searchCommons(query,args.per)
        except Exception as err:
            print(f"search failed {query}: {err}")
            continue
        for idx,imgUrl in enumerate(urls):
            outPath=outDir/f"unrel_{tag}_{idx}.jpg"
            if outPath.exists():
                continue
            try:
                outPath.write_bytes(fetchBytes(imgUrl))
            except Exception as err:
                print(f"save failed {outPath.name}: {err}")
            time.sleep(0.5)
        print(f"got {len(urls)} for {query}")

    total=len(list(outDir.glob("*.jpg")))
    print(f"nonleaf_photos has {total} jpgs now")


if __name__=="__main__":
    main()