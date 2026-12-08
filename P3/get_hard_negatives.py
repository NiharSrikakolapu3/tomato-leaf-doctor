from __future__ import annotations

import argparse,json,time
import urllib.parse
import urllib.request
from pathlib import Path

wikiApi="https://commons.wikimedia.org/w/api.php"
wikiHeaders={"User-Agent":"leaf-doctor-class-project/1.0 (student project)"}
p3Dir=Path(__file__).resolve().parent

nonleafCats={
    "soil":"garden soil",
    "mulch":"wood chip mulch",
    "fence":"wooden fence",
    "pot":"empty flower pot",
    "hose":"garden hose",
    "brick":"brick wall",
    "shed":"garden shed",
    "hand":"human hand close-up",
}
otherleafCats={
    "potato":"potato plant leaves",
    "pepper":"pepper plant leaves",
    "basil":"basil leaf",
    "maple":"maple leaf",
}


def fetchBytes(url:str)->bytes:
    req=urllib.request.Request(url,headers=wikiHeaders)
    with urllib.request.urlopen(req,timeout=30) as resp:
        return resp.read()


def searchCommons(query:str,limit:int)->list[str]:
    params={
        "action":"query","generator":"search","gsrsearch":f"{query} filetype:bitmap","gsrnamespace":6,
        "gsrlimit":limit*4,"prop":"imageinfo","iiprop":"url|mime","iiurlwidth":800,"format":"json",
    }
    payload=json.loads(fetchBytes(f"{wikiApi}?{urllib.parse.urlencode(params)}"))
    pages=sorted(payload.get("query",{}).get("pages",{}).values(),key=lambda p:p.get("index",0))
    urls=[p["imageinfo"][0]["thumburl"] for p in pages if p.get("imageinfo") and p["imageinfo"][0].get("mime")=="image/jpeg"]
    return urls[:limit]


def downloadImages(categories:dict[str,str],outDir:Path,perCat:int)->None:
    outDir.mkdir(exist_ok=True)
    for tag,query in categories.items():
        try:
            urls=searchCommons(query,perCat)
        except Exception as exc:
            print(f"search failed for {query}: {exc}")
            continue
        for idx,imgUrl in enumerate(urls):
            outFile=outDir/f"hard_{tag}_{idx}.jpg"
            if outFile.exists():
                continue
            try:
                outFile.write_bytes(fetchBytes(imgUrl))
            except Exception as exc:
                print(f"save failed for {outFile.name}: {exc}")
            time.sleep(0.5)
        print(f"fetched {len(urls)} for {query}")


def main()->None:
    ap=argparse.ArgumentParser()
    ap.add_argument("--per",type=int,default=3)
    args=ap.parse_args()

    downloadImages(nonleafCats,p3Dir/"nonleaf_photos",args.per)
    downloadImages(otherleafCats,p3Dir/"otherleaf_photos",args.per)

    nonleafCount=len(list((p3Dir/"nonleaf_photos").glob("*.jpg")))
    otherleafCount=len(list((p3Dir/"otherleaf_photos").glob("*.jpg")))
    print(f"\ndone: {nonleafCount} nonleaf, {otherleafCount} otherleaf")


if __name__=="__main__":
    main()