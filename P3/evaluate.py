from __future__ import annotations

import argparse
import json
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from finder import (
    OUT_DIR,
    P3_DIR,
    LeafFinder,
    boxToArray,
    detectFiles,
    detectPhotos,
    local_path,
    open_rgb,
    photoToArray,
    PLANTDOC_DIR,
)
from classifier import model as p2Model
from classifier import plantdoc
from classifier.config import ARMS, CLASS_NAMES, NUM_CLASSES, RUNS_DIR, SEEDS

nonleafDir=P3_DIR/"nonleaf_photos"
iouHit=0.5
maxReject=0.05


def getDevData():
    devBoxes,devPhotos=plantdoc.load_or_make_split(plantdoc.download())
    devPhotos=devPhotos[devPhotos["split"]=="dev"].reset_index(drop=True)
    devBoxes=devBoxes[devBoxes["split"]=="dev"]
    return devBoxes,devPhotos


def getLabeledBoxes(boxData:pd.DataFrame,root=PLANTDOC_DIR)->dict[str,np.ndarray]:
    boxes={}
    # plantdoc box coords are in original image pixels so scale to whatever size PIL opens
    for (official,filename),rows in boxData.groupby(["official","filename"]):
        with Image.open(local_path(root,official,filename)) as img:
            imgW,imgH=img.size
        scaleX=imgW/rows["width"].to_numpy()
        scaleY=imgH/rows["height"].to_numpy()
        coords=rows[["xmin","ymin","xmax","ymax"]].to_numpy()
        scales=np.array([scaleX[0],scaleY[0],scaleX[0],scaleY[0]])
        boxes[f"{official}/{filename}"]=(coords*scales).astype(np.float32)
    return boxes


def computeIouMatrix(boxesA,boxesB):
    boxesA=np.atleast_2d(boxesA)
    boxesB=np.atleast_2d(boxesB)

    areaA=(boxesA[:,2]-boxesA[:,0])*(boxesA[:,3]-boxesA[:,1])
    areaB=(boxesB[:,2]-boxesB[:,0])*(boxesB[:,3]-boxesB[:,1])

    interX0=np.maximum(boxesA[:,None,0],boxesB[None,:,0])
    interY0=np.maximum(boxesA[:,None,1],boxesB[None,:,1])
    interX1=np.minimum(boxesA[:,None,2],boxesB[None,:,2])
    interY1=np.minimum(boxesA[:,None,3],boxesB[None,:,3])

    interArea=np.clip(interX1-interX0,0,None)*np.clip(interY1-interY0,0,None)
    unionArea=areaA[:,None]+areaB[None,:]-interArea
    return interArea/np.maximum(unionArea,1e-9)


def computeOverlapTable(det:dict,photoDf:pd.DataFrame,gtBoxes:dict)->pd.DataFrame:
    rows=[]
    officials=photoDf["official"].tolist()
    filenames=photoDf["filename"].tolist()
    classNames=photoDf["class_name"].tolist()

    for idx in range(len(officials)):
        official=officials[idx]
        filename=filenames[idx]
        key=f"{official}/{filename}"
        truthBoxes=gtBoxes[key]

        rawBoxes=det["boxes"][idx]
        predBoxes=rawBoxes[~np.isnan(rawBoxes).any(axis=1)]
        iouMat=computeIouMatrix(predBoxes,truthBoxes)

        hasMatch=len(predBoxes)>0 and iouMat.size>0
        maxIoU=float(iouMat[0].max()) if hasMatch else 0.0
        foundCount=int((iouMat.max(axis=0)>=iouHit).sum()) if hasMatch else 0

        rows.append({
            "key":key,
            "class_name":classNames[idx],
            "n_leaves":len(truthBoxes),
            "top1_score":det["scores"][idx,0],
            "top1_iou":maxIoU,
            "leaves_found_topk":foundCount,
        })
    return pd.DataFrame(rows)


def summarizeOverlap(tableDf:pd.DataFrame)->pd.DataFrame:
    def summarize(df):
        totalLeaves=int(df["n_leaves"].sum())
        foundLeaves=int(df["leaves_found_topk"].sum())
        return pd.Series({
            "photos":len(df),
            "mean_top1_iou":float(df["top1_iou"].mean()),
            f"top1_hit@{iouHit}":float((df["top1_iou"]>=iouHit).mean()),
            f"leaf_recall_top5@{iouHit}":foundLeaves/totalLeaves if totalLeaves>0 else 0.0,
        })

    perClass=tableDf.groupby("class_name").apply(summarize).reindex(CLASS_NAMES)
    perClass.loc["ALL"]=summarize(tableDf)
    return perClass.round(3)


def plotExampleImages(photoDf,det,gtBoxes,n:int=12,path=OUT_DIR/"examples.png")->None:
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    rng=np.random.default_rng(0)
    chosen=rng.choice(len(photoDf),size=min(n,len(photoDf)),replace=False)
    fig,axes=plt.subplots(3,4,figsize=(16,12))

    flatAxes=axes.ravel()
    for pos,idx in enumerate(chosen):
        ax=flatAxes[pos]
        official=photoDf.loc[idx,"official"]
        filename=photoDf.loc[idx,"filename"]
        ax.imshow(open_rgb(local_path(PLANTDOC_DIR,official,filename)))

        for x0,y0,x1,y1 in gtBoxes[f"{official}/{filename}"]:
            ax.add_patch(patches.Rectangle((x0,y0),x1-x0,y1-y0,fill=False,ec="lime",lw=2))

        x0,y0,x1,y1=det["boxes"][idx,0]
        ax.add_patch(patches.Rectangle((x0,y0),x1-x0,y1-y0,fill=False,ec="red",lw=2))
        ax.set_title(f"{photoDf.loc[idx,'class_name']}  score {det['scores'][idx,0]:.2f}",fontsize=9)
        ax.axis("off")

    fig.suptitle("green = labeled leaves, red = finder top box")
    fig.tight_layout()
    fig.savefig(path,dpi=110)
    plt.close(fig)


def pickScoreCutoff(topScores:np.ndarray,maxRejectShare:float=maxReject)->float:
    sortedScores=np.sort(topScores)
    # 5% max drop on dev leaves seemed reasonable when I tested cutoffs
    nReject=int(np.ceil(maxRejectShare*len(sortedScores)))-1
    return float(sortedScores[max(nReject,0)])


def checkNonLeafPhotos(finder:LeafFinder,cutoff:float,devScores:np.ndarray)->dict|None:
    files=sorted(p for p in nonleafDir.iterdir() if p.suffix.lower() in {".jpg",".jpeg",".png",".webp"}) if nonleafDir.exists() else []
    # don't crash if someone runs eval before pulling nonleaf photos
    if not files:
        print(f"no photos in {nonleafDir} yet, skipping non-leaf check")
        return None

    res=detectFiles(files,finder)
    topScores=res["scores"][:,0]
    out={
        "cutoff":cutoff,
        "dev_rejected":float((devScores<cutoff).mean()),
        "nonleaf_photos":len(files),
        "nonleaf_rejected":float((topScores<cutoff).mean()),
    }
    pd.DataFrame({"file":res["keys"],"top1_score":topScores,"rejected":(topScores<cutoff).tolist()}).to_csv(OUT_DIR/"nonleaf_scores.csv",index=False)
    return out


def compareRoles(det:dict,photoDf:pd.DataFrame,device:str)->pd.DataFrame:
    # skip mixed images here since single-label accuracy wouldn't be fair
    keepMask=(~photoDf["mixed"]).to_numpy()
    subsetDf=photoDf[keepMask].reset_index(drop=True)
    labelsArr=subsetDf["label"].to_numpy()
    wholePhotos=plantdoc.load_photos(subsetDf,cache_name="pd_dev_photos_256")

    subsetOfficials=subsetDf["official"].tolist()
    subsetFilenames=subsetDf["filename"].tolist()
    filteredBoxes=det["boxes"][keepMask]

    cropList=[
        boxToArray(open_rgb(local_path(PLANTDOC_DIR,o,f)),filteredBoxes[idx,0])
        for idx,(o,f) in enumerate(zip(subsetOfficials,subsetFilenames))
    ]
    inputs={"whole photo":wholePhotos,"finder top box":np.stack(cropList)}
    keyArr=np.array([f"{o}/{f}" for o,f in zip(subsetOfficials,subsetFilenames)],dtype=object)

    rows=[]
    # Only P2's two arms. The restored runs also hold an older lab-only pilot this code cannot load.
    ckpts=[RUNS_DIR/arm/f"seed{seed}"/"model.pt" for arm in ("baseline","change") for seed in (0,1,2)]
    for ckpt in [c for c in ckpts if c.exists()]:
        cfg=json.loads((ckpt.parent/"metrics.json").read_text())["config"]
        arm=cfg["arm"]
        seed=cfg["seed"]
        print(f"scoring {ckpt.parent.name}: arm={arm} seed={seed}")

        net=p2Model.load(ckpt,device)
        for inputName,imageBatch in inputs.items():
            logitArr=p2Model.predict_logits(net,imageBatch,128,device)
            predArr=logitArr.argmax(1)
            tag="whole" if inputName=="whole photo" else "crop"
            np.savez_compressed(OUT_DIR/f"dev_logits_{tag}_{arm}_seed{seed}.npz",logits=logitArr,labels=labelsArr,keys=keyArr)

            rows.append({
                "arm":arm,
                "seed":seed,
                "input":inputName,
                "macro_f1":f1_score(labelsArr,predArr,average="macro",labels=list(range(NUM_CLASSES)),zero_division=0),
                "acc":accuracy_score(labelsArr,predArr),
            })
    return pd.DataFrame(rows)


def decideRole(runDf:pd.DataFrame)->str:
    perArm=runDf.groupby(["arm","input"])[["macro_f1","acc"]].mean().round(4)
    print("\nmean over seeds, per arm\n",perArm.to_string())
    both=runDf.groupby("input")[["macro_f1","acc"]].mean().round(4)
    print("\nmean of both arms (decides the finder's role)\n",both.to_string())
    winner=both["macro_f1"].idxmax()
    verdict="classifier gets finder crops" if winner=="finder top box" else "finder only checks for a usable leaf; classifier gets whole photos"
    return f"-> {verdict}"


def main()->None:
    ap=argparse.ArgumentParser()
    ap.add_argument("--skip-roles",action="store_true")
    ap.add_argument("--overwrite",action="store_true",help="rerun OWLv2 instead of using cached boxes")
    ap.add_argument("--batch-size",type=int,default=8)
    args=ap.parse_args()

    OUT_DIR.mkdir(exist_ok=True)
    # batch 8 doesn't blow up memory on my laptop gpu
    device="cuda" if torch.cuda.is_available() else "cpu"

    boxesDf,photosDf=getDevData()
    gtMap=getLabeledBoxes(boxesDf)
    print(f"{len(photosDf)} dev photos, {len(boxesDf)} labeled leaf boxes")

    finder=LeafFinder(device)
    det=detectPhotos(photosDf,finder,cacheName="owl_dev",batchSize=args.batch_size,overwrite=args.overwrite)

    tbl=computeOverlapTable(det,photosDf,gtMap)
    tbl.to_csv(OUT_DIR/"overlap_per_photo.csv",index=False)
    summaryTbl=summarizeOverlap(tbl)
    summaryTbl.to_csv(OUT_DIR/"overlap_summary.csv")
    print("\nIoU of the top-scoring box vs labeled leaves\n",summaryTbl.to_string())
    plotExampleImages(photosDf,det,gtMap)

    topScores=det["scores"][:,0]
    bestCutoff=pickScoreCutoff(topScores)
    rejectRatio=float((topScores<bestCutoff).mean())
    print(f"\nfinder score cutoff (rejects {rejectRatio:.1%} of dev photos): {bestCutoff:.4f}")

    checkRes=checkNonLeafPhotos(finder,bestCutoff,topScores)
    if checkRes:
        print(pd.Series(checkRes).to_string())

    if not args.skip_roles:
        runResults=compareRoles(det,photosDf,device)
        # still keeping this reminder in case runs folder is empty on a fresh clone
        if runResults.empty:
            print("\nno P2 checkpoints found - extract them with: git archive 5515af7 P2/runs | tar -x -C ..  (from P3/), then rerun for the role comparison")
        else:
            runResults.to_csv(OUT_DIR/"role_comparison.csv",index=False)
            print(decideRole(runResults))


if __name__=="__main__":
    main()