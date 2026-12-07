from __future__ import annotations
import numpy as np
import torch
from PIL import Image, ImageDraw

import argparse
from pathlib import Path
from finder import OUT_DIR, LeafFinder, boxToArray, cropWithMargin, open_rgb, photoToArray
from classifier import model as p2Model
from classifier.config import CLASS_NAMES, RUNS_DIR

DEFAULT_CUTOFF=0.0551   # from evaluate.py which should reject 4% of dev photos


def getTop2(logits: np.ndarray) -> str:
    probs=torch.from_numpy(logits).softmax(-1).numpy()
    best=np.argsort(-probs)[:2]
    return ", ".join(f"{CLASS_NAMES[i]} {probs[i]:.2f}" for i in best)


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument("photos",nargs="+",type=Path)
    parser.add_argument("--cutoff",type=float,default=DEFAULT_CUTOFF)
    parser.add_argument("--no-classifier",action="store_true")
    args=parser.parse_args()

    dev="cuda" if torch.cuda.is_available() else "cpu"
    finder=LeafFinder(dev)

    net=None
    if not args.no_classifier:
        ckpts=sorted(RUNS_DIR.rglob("model.pt"))
        if ckpts:
            print(f"classifier: {ckpts[0].parent.name}")
            net=p2Model.load(ckpts[0],dev)
        else:
            print("no P2 checkpoint found - finder only")

    OUT_DIR.mkdir(exist_ok=True)
    
    for idx, imgPath in enumerate(args.photos):
        # print(f"DEBUG [Item {idx}]: working on {imgPath}")
        
        img=open_rgb(imgPath)
        res=finder.detect([img],topK=1)[0]
        box,score=res["boxes"][0],float(res["scores"][0])
        
        verdict="RETAKE (below cutoff)" if score < args.cutoff else "usable leaf"
        print(f"\n[{idx+1}/{len(args.photos)}] {imgPath.name}: top score {score:.4f} -> {verdict}")

        if net is not None:
            inputs=np.stack([photoToArray(img),boxToArray(img,box)])
            logits=p2Model.predict_logits(net,inputs,2,dev)
            print(f"  whole photo : {getTop2(logits[0])}")
            print(f"  finder crop : {getTop2(logits[1])}")

        # hacky side-by-side stitch to inspect what the detector grabbed
        shown=img.copy()
        ImageDraw.Draw(shown).rectangle([float(v) for v in box],outline="red",width=max(3,img.width // 200))
        crop=cropWithMargin(img,box)
        
        panelH=450
        panels=[im.resize((max(1,round(im.width * panelH / im.height)),panelH)) for im in (shown,crop)]
        canvas=Image.new("RGB",(sum(im.width for im in panels),panelH),"white")
        x=0
        for p in panels:
            canvas.paste(p,(x,0))
            x+=p.width
            
        outFile=OUT_DIR/f"try_{imgPath.stem}.png"
        canvas.save(outFile)
        print(f"  saved {outFile}")


if __name__ == "__main__":
    main()