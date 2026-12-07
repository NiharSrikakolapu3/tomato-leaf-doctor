from __future__ import annotations

import argparse,json,time
import urllib.parse
import urllib.request
from pathlib import Path

wikiApi="https://commons.wikimedia.org/w/api.php"
wikiHeaders= {"User-Agent":"leaf-doctor-class-project/1.0 (student project)"}
p3Dir=Path(__file__).resolve().parent

nonleafDict={
    "soil":"garden soil",
    "mulch":"wood chip mulch",
    "fence":"wooden fence",
    "pot":"empty flower pot",
    "hose":"garden hose",
    "brick":"brick wall",
    "shed":"garden shed",
    "hand":"human hand close-up",
}
otherleafDict={
    "potato":"potato plant leaves",
    "pepper":"pepper plant leaves",
    "basil":"basil leaf",
    "maple":"maple leaf",
}


def fetchData(urlStr:str)->bytes:
    # 1. trying to figure out why this not working - connection timeout on Wikimedia API?
    # badReq=urllib.request.Request
    with urllib.request.urlopen(urllib.request.Request(urlStr,headers=wikiHeaders),timeout=30) as respObj:
        return respObj.read()


def searchCommons(query_string:str,limitVal:int)->list[str]:
    paramsDict={
        "action":"query","generator":"search","gsrsearch":f"{query_string} filetype:bitmap","gsrnamespace":6,
        "gsrlimit":limitVal*4,"prop":"imageinfo","iiprop":"url|mime","iiurlwidth":800,"format":"json",
    }
    dataJson=json.loads(fetchData(f"{wikiApi}?{urllib.parse.urlencode(paramsDict)}"))
    pageList=sorted(dataJson.get("query",{}).get("pages",{}).values(),key=lambda page:page.get("index",0))
    urlList=[p["imageinfo"][0]["thumburl"] for p in pageList if p.get("imageinfo") and p["imageinfo"][0].get("mime")=="image/jpeg"]
    return urlList[:limitVal]


def downloadImages(group_dict:dict[str,str],folderPath:Path,per_val:int)->None:
    folderPath.mkdir(exist_ok=True)
    # 2. : checking iteration loop over negative image categories
    for tagStr,queryStr in group_dict.items():
        try:
            url_list=searchCommons(queryStr,per_val)
        except Exception as errObj: 
            print(f"I failed searching {queryStr}: {errObj}")
            continue
        for iVal,imgUrl in enumerate(url_list):
            destPath=folderPath/f"hard_{tagStr}_{iVal}.jpg"
            if destPath.exists():
                continue
            try:
                destPath.write_bytes(fetchData(imgUrl))
            except Exception as errObj:  
                print(f"I couldn't save {destPath.name}: {errObj}")
            time.sleep(0.5)
        print(f"I pulled {len(url_list)} photos for {queryStr}")


def main()->None:
    parserObj=argparse.ArgumentParser()
    parserObj.add_argument("--per",type=int,default=3)
    parsedArgs=parserObj.parse_args()

    downloadImages(nonleafDict,p3Dir/"nonleaf_photos",parsedArgs.per)
    downloadImages(otherleafDict,p3Dir/"otherleaf_photos",parsedArgs.per)
    
    nonLeafCount=len(list((p3Dir/"nonleaf_photos").glob("*.jpg")))
    otherLeafCount=len(list((p3Dir/"otherleaf_photos").glob("*.jpg")))
    print(f"\nfetched {nonLeafCount} nonleaf and {otherLeafCount} otherleaf images")


if __name__=="__main__":
    main()