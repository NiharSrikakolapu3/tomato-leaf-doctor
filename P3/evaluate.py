from __future__ import annotations
import argparse,json
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score,f1_score
from finder import (OUT_DIR,P3_DIR,LeafFinder,boxToArray,detectFiles,detectPhotos,local_path,open_rgb,
                    photoToArray,PLANTDOC_DIR)
from classifier import model as p2Model
from classifier import plantdoc
from classifier.config import ARMS,CLASS_NAMES,NUM_CLASSES,RUNS_DIR,SEEDS

nonleafDir=P3_DIR/"nonleaf_photos"
iouHit=0.5
maxReject=0.05


def getDevData():
    devBoxes,devPhotos=plantdoc.load_or_make_split(plantdoc.download())
    devPhotos=devPhotos[devPhotos["split"]=="dev"].reset_index(drop=True)
    devBoxes=devBoxes[devBoxes["split"]=="dev"]
    return devBoxes,devPhotos


def getLabeledBoxes(boxData:pd.DataFrame,root=PLANTDOC_DIR)->dict[str,np.ndarray]:
    boxDict={}
    # hopefully the scale factors line up right
    grouped=boxData.groupby(["official","filename"])
    for (official,filename),rows in grouped:
        with Image.open(local_path(root,official,filename)) as imgObj:
            imgW,imgH=imgObj.size
        scaleX=imgW/rows["width"].to_numpy()
        scaleY=imgH/rows["height"].to_numpy()
        
        coords=rows[["xmin","ymin","xmax","ymax"]].to_numpy()
        scales=np.array([scaleX[0],scaleY[0],scaleX[0],scaleY[0]])
        boxDict[f"{official}/{filename}"]=(coords*scales).astype(np.float32)
    return boxDict

def computeIouMatrix(boxesA, boxesB):
    # Ensure proper shapes to prevent broadcasting errors
    boxesA = np.atleast_2d(boxesA)
    boxesB = np.atleast_2d(boxesB)
    
    # Calculate areas
    areaA = (boxesA[:, 2] - boxesA[:, 0]) * (boxesA[:, 3] - boxesA[:, 1])
    areaB = (boxesB[:, 2] - boxesB[:, 0]) * (boxesB[:, 3] - boxesB[:, 1])
    
    # Intersections
    interX0 = np.maximum(boxesA[:, None, 0], boxesB[None, :, 0])
    interY0 = np.maximum(boxesA[:, None, 1], boxesB[None, :, 1])
    interX1 = np.minimum(boxesA[:, None, 2], boxesB[None, :, 2])
    interY1 = np.minimum(boxesA[:, None, 3], boxesB[None, :, 3])
    
    interArea = np.clip(interX1 - interX0, 0, None) * np.clip(interY1 - interY0, 0, None)
    unionArea = areaA[:, None] + areaB[None, :] - interArea
    
    return interArea / np.maximum(unionArea, 1e-9)

def computeOverlapTable(detDict:dict,photoDf:pd.DataFrame,gtDict:dict)->pd.DataFrame:
    tableRows=[]
    officials=photoDf["official"].tolist()
    filenames=photoDf["filename"].tolist()
    classNames=photoDf["class_name"].tolist()
    
    for myIdx in range(len(officials)):
        official=officials[myIdx]
        filename=filenames[myIdx]
        keyStr=f"{official}/{filename}"
        truthBoxes=gtDict[keyStr]
        
        rawBoxes=detDict["boxes"][myIdx]
        predBoxes=rawBoxes[~np.isnan(rawBoxes).any(axis=1)] if len(rawBoxes)>0 else np.zeros((0,4),dtype=np.float32)
        
        iouMat=computeIouMatrix(predBoxes,truthBoxes) if len(predBoxes)>0 else np.zeros((0,len(truthBoxes)))
        
        maxIoU=0.0
        if len(predBoxes)>0 and iouMat.size>0:
            maxIoU=float(iouMat[0].max())
        
        foundCount=int((iouMat.max(axis=0)>=iouHit).sum()) if len(predBoxes)>0 and iouMat.size>0 else 0
                    
        tableRows.append(
            {
                "key":keyStr,
                "class_name":classNames[myIdx],
                "n_leaves":len(truthBoxes),
                "top1_score":detDict["scores"][myIdx,0],
                "top1_iou":maxIoU,
                "leaves_found_topk":foundCount,
            }
        )
    return pd.DataFrame(tableRows)


def summarizeOverlap(tableDf:pd.DataFrame)->pd.DataFrame:
    def summarize(df):
        photosCount=len(df)
        if photosCount==0:
            return pd.Series(
                {
                    "photos":0,
                    "mean_top1_iou":0.0,
                    f"top1_hit@{iouHit}":0.0,
                    f"leaf_recall_top5@{iouHit}":0.0,
                }
            )
        
        meanTop1Iou=float(df["top1_iou"].mean())
        top1HitRate=float((df["top1_iou"]>=iouHit).mean())
        totalLeaves=int(df["n_leaves"].sum())
        foundLeaves=int(df["leaves_found_topk"].sum())
        recall=foundLeaves/totalLeaves if totalLeaves>0 else 0.0
        
        return pd.Series(
            {
                "photos":photosCount,
                "mean_top1_iou":meanTop1Iou,
                f"top1_hit@{iouHit}":top1HitRate,
                f"leaf_recall_top5@{iouHit}":recall,
            }
        )

    perClass=tableDf.groupby("class_name").apply(summarize).reindex(CLASS_NAMES)
    perClass.loc["ALL"]=summarize(tableDf)
    return perClass.round(3)


def plotExampleImages(photoDf,detDict,gtDict,n:int=12,path=OUT_DIR/"examples.png")->None:
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    rng=np.random.default_rng(0)
    chosenIndices=rng.choice(len(photoDf),size=min(n,len(photoDf)),replace=False)
    fig,axes=plt.subplots(3,4,figsize=(16,12))
    
    flatAxes=axes.ravel()
    for loopIdx,i in enumerate(chosenIndices):
        ax=flatAxes[loopIdx]
        official=photoDf.loc[i,"official"]
        filename=photoDf.loc[i,"filename"]
        ax.imshow(open_rgb(local_path(PLANTDOC_DIR,official,filename)))
        
        for x0,y0,x1,y1 in gtDict[f"{official}/{filename}"]:
            ax.add_patch(patches.Rectangle((x0,y0),x1-x0,y1-y0,fill=False,ec="lime",lw=2))
        
        x0,y0,x1,y1=detDict["boxes"][i,0]
        ax.add_patch(patches.Rectangle((x0,y0),x1-x0,y1-y0,fill=False,ec="red",lw=2))
        ax.set_title(f"{photoDf.loc[i,'class_name']}  score {detDict['scores'][i,0]:.2f}",fontsize=9)
        ax.axis("off")
        
    fig.suptitle("green = labeled leaves, red = finder top box")
    fig.tight_layout()
    fig.savefig(path,dpi=110)
    plt.close(fig)


def pickScoreCutoff(topScores:np.ndarray,maxRejectVal:float=maxReject)->float:
    sortedScores=np.sort(topScores)
    # not sure if this needs an extra epsilon or not
    nReject=int(np.ceil(maxRejectVal*len(sortedScores)))-1
    return float(sortedScores[max(nReject,0)])


def checkNonLeafPhotos(finderObj:LeafFinder,cutoffVal:float,devScores:np.ndarray)->dict|None:
    # wait let me double check directory existence first
    fileList=[]
    if nonleafDir.exists():
        for p in nonleafDir.iterdir():
            if p.suffix.lower() in {".jpg",".jpeg",".png",".webp"}:
                fileList.append(p)
    fileList=sorted(fileList)
    
    if not fileList:
        print(f"no photos in {nonleafDir} yet - skipping the non-leaf check")
        return None

    resDict=detectFiles(fileList,finderObj)
    topScores=resDict["scores"][:,0]
    
    devRejectedRatio=float((devScores<cutoffVal).mean()) if len(devScores)>0 else 0.0
    nonleafRejectedRatio=float((topScores<cutoffVal).mean()) if len(topScores)>0 else 0.0

    outDict={
        "cutoff":cutoffVal,
        "dev_rejected":float(devRejectedRatio),
        "nonleaf_photos":len(fileList),
        "nonleaf_rejected":float(nonleafRejectedRatio),
    }
    
    rejectedFlags=(topScores<cutoffVal).tolist()
        
    pd.DataFrame({"file":resDict["keys"],"top1_score":topScores,"rejected":rejectedFlags}).to_csv(OUT_DIR/"nonleaf_scores.csv",index=False)
    return outDict


def compareRoles(detDict:dict,photoDf:pd.DataFrame,deviceStr:str)->pd.DataFrame:
    keepMask=[]
    for m in photoDf["mixed"]:
        keepMask.append(not m)
    keepMaskArr=np.array(keepMask)
    
    subsetDf=photoDf[keepMaskArr].reset_index(drop=True)
    labelsArr=subsetDf["label"].to_numpy()

    wholePhotos=plantdoc.load_photos(subsetDf,cache_name="pd_dev_photos_256")
    
    cropList=[]
    subsetOfficials=subsetDf["official"].tolist()
    subsetFilenames=subsetDf["filename"].tolist()
    filteredBoxes=detDict["boxes"][keepMaskArr]
    
    # Kept this loop for processing and extracting crop arrays per image as requested!
    for myIdx in range(len(subsetDf)):
        o=subsetOfficials[myIdx]
        f=subsetFilenames[myIdx]
        boxCoords=filteredBoxes[myIdx,0]
        imgObj=open_rgb(local_path(PLANTDOC_DIR,o,f))
        cropArr=boxToArray(imgObj,boxCoords)
        cropList.append(cropArr)
    cropCubes=np.stack(cropList)
    
    inputDict={"whole photo":wholePhotos,"finder top box":cropCubes}
    
    keyStrs=[]
    for o,f in zip(subsetOfficials,subsetFilenames):
        keyStrs.append(f"{o}/{f}")
    keyArr=np.array(keyStrs,dtype=object)

    rowList=[]
    # this ought to be okay for grabbing metrics
    ckpts=sorted(RUNS_DIR.rglob("model.pt"))
    for myCkpt in ckpts:
        metricsPath=myCkpt.parent/"metrics.json"
        cfg=json.loads(metricsPath.read_text())["config"]
        armName=cfg["arm"]
        seedVal=cfg["seed"]
        print(f"scoring {myCkpt.parent.name}: arm={armName} seed={seedVal}")

        netObj=p2Model.load(myCkpt,deviceStr)
        for inputName,imageBatch in inputDict.items():
            logitArr=p2Model.predict_logits(netObj,imageBatch,128,deviceStr)
            predArr=logitArr.argmax(1)
            tagStr="whole" if inputName=="whole photo" else "crop"
            np.savez_compressed(OUT_DIR/f"dev_logits_{tagStr}_{armName}_seed{seedVal}.npz",logits=logitArr,labels=labelsArr,keys=keyArr)
            
            macroF1=f1_score(labelsArr,predArr,average="macro",labels=list(range(NUM_CLASSES)),zero_division=0)
            accVal=accuracy_score(labelsArr,predArr)
            
            rowList.append(
                {
                    "arm":armName,"seed":seedVal,"input":inputName,
                    "macro_f1":macroF1,
                    "acc":accVal,
                }
            )
    return pd.DataFrame(rowList)


def decideRole(runDf:pd.DataFrame)->str:
    perArmStat=runDf.groupby(["arm","input"])[["macro_f1","acc"]].mean().round(4)
    print("\nmean over seeds, per arm\n",perArmStat.to_string())
    bothStat=runDf.groupby("input")[["macro_f1","acc"]].mean().round(4)
    print("\nmean of both arms (decides the finder's role)\n",bothStat.to_string())
    winnerStr=bothStat["macro_f1"].idxmax()
    verdictStr="classifier gets finder crops" if winnerStr=="finder top box" else "finder only checks for a usable leaf; classifier gets whole photos"
    return f"-> {verdictStr}"


def main()->None:
    parserObj=argparse.ArgumentParser()
    parserObj.add_argument("--skip-roles",action="store_true")
    parserObj.add_argument("--overwrite",action="store_true",help="rerun OWLv2 instead of using cached boxes")
    parserObj.add_argument("--batch-size",type=int,default=8)
    parsedArgs=parserObj.parse_args()

    OUT_DIR.mkdir(exist_ok=True)
    devDevice="cuda" if torch.cuda.is_available() else "cpu"

    boxesDf,photosDf=getDevData()
    gtMap=getLabeledBoxes(boxesDf)
    print(f"{len(photosDf)} dev photos, {len(boxesDf)} labeled leaf boxes")

    finderObj=LeafFinder(devDevice)
    detResult=detectPhotos(photosDf,finderObj,cacheName="owl_dev",batchSize=parsedArgs.batch_size,overwrite=parsedArgs.overwrite)

    tbl=computeOverlapTable(detResult,photosDf,gtMap)
    tbl.to_csv(OUT_DIR/"overlap_per_photo.csv",index=False)
    summaryTbl=summarizeOverlap(tbl)
    summaryTbl.to_csv(OUT_DIR/"overlap_summary.csv")
    print("\nIoU of the top-scoring box vs labeled leaves\n",summaryTbl.to_string())
    plotExampleImages(photosDf,detResult,gtMap)

    bestCutoff=pickScoreCutoff(detResult["scores"][:,0])
    
    topScores=detResult["scores"][:,0]
    rejectRatio=float((topScores<bestCutoff).mean()) if len(topScores)>0 else 0.0
    
    print(f"\nfinder score cutoff (rejects {rejectRatio:.1%} of dev photos): {bestCutoff:.4f}")
    checkRes=checkNonLeafPhotos(finderObj,bestCutoff,topScores)
    if checkRes:
        print(pd.Series(checkRes).to_string())

    if not parsedArgs.skip_roles:
        runResults=compareRoles(detResult,photosDf,devDevice)
        if runResults.empty:
            print("\nno P2 checkpoints found - get ../P2/runs/ from David, then rerun for the role comparison")
        else:
            runResults.to_csv(OUT_DIR/"role_comparison.csv",index=False)
            print(decideRole(runResults))


if __name__=="__main__":
    main()