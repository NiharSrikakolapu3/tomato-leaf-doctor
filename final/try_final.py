import argparse
import importlib
import json
import sys
from pathlib import Path

hereDir=Path(__file__).resolve().parent
sys.path.insert(0,str(hereDir))

nameMap={
    "bacterial-spot":"bacterial_spot",
    "early-blight":"early_blight",
    "late-blight":"late_blight",
    "leaf-mold":"leaf_mold",
    "septoria": "septoria_leaf_spot",
    "mosaic-virus":"mosaic_virus",
    "yellow-leaf-curl":"yellow_leaf_curl_virus",
    "healthy":"healthy",
}

def main():
    a=argparse.ArgumentParser()
    a.add_argument("photos",nargs="*",type=Path)
    a.add_argument("--module",default="final_pipeline")
    a.add_argument("--runs",type=Path,default=hereDir.parent/"P2"/"runs")
    a.add_argument("--run",default="change_ensemble")
    a.add_argument("--dev",type=int,default=0)
    b=a.parse_args()
    fp=importlib.import_module(b.module)
    doctor=fp.FinalLeafDoctor(b.runs,run=b.run)
    items=[(p.name,fp.openPhoto(p),None) for p in b.photos]
    if b.dev:
        from classifier import plantdoc
        from classifier.config import PLANTDOC_DIR

        _,photos=plantdoc.load_or_make_split(plantdoc.download())
        photos=photos[(photos["split"]=="dev")&~photos["mixed"]].head(b.dev)
        for o,f,c in zip(photos["official"],photos["filename"],photos["class_name"]):
            items.append((f"{o}/{f}",plantdoc.open_rgb(plantdoc.local_path(PLANTDOC_DIR,o,f)),nameMap[c]))

    if not items:
        raise SystemExit("need photos or --dev N")

    traces={}
    for name,image,truth in items:
        t=doctor.diagnose(image)
        traces[name]=t
        print(f"{name}: {t['route']} (true={truth})")

    out=hereDir/"try_final_traces.json"
    out.write_text(json.dumps(traces,indent=2,default=str))
    print(f"saved {out.name}")

if __name__=="__main__":
    main()