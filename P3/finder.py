from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
p3Dir=Path(__file__).resolve().parent
repoRoot=p3Dir.parent
P3_DIR=p3Dir 
p2Dir=repoRoot/"P2"
if str(p2Dir) not in sys.path:
    sys.path.insert(0,str(p2Dir))

from classifier.config import PLANTDOC_DIR,STORE_SIZE  
from classifier.data import resize_center  
from classifier.plantdoc import BOX_MARGIN,local_path,open_rgb  

MODEL_ID="google/owlv2-base-patch16-ensemble"
MY_PROMPTS=["a tomato leaf","a photo of a tomato leaf"]
OUT_DIR=p3Dir/"outputs"
MY_TOP_K=5


# This will be part 1 of part 3-  i will implement the leafFinder
class LeafFinder:
    def __init__(self,dev:str|None=None,modelName:str=MODEL_ID,prompts:list[str]=MY_PROMPTS):
        from transformers import Owlv2ForObjectDetection,Owlv2Processor

        if dev:
            chosenDev=dev
        else:
            if torch.cuda.is_available():
                chosenDev="cuda"
            else:
                chosenDev="cpu"
        self.dev=torch.device(chosenDev)
        self.tags=prompts
        self.proc=Owlv2Processor.from_pretrained(modelName)
        
        if self.dev.type=="cuda":
            myDtype=torch.float16
        else:
            myDtype=torch.float32
            
        self.mod=Owlv2ForObjectDetection.from_pretrained(modelName,torch_dtype=myDtype).to(self.dev).eval()
        self.dtype=myDtype

    @torch.no_grad()
    def detect(self,imgs:list[Image.Image],topK:int=MY_TOP_K)->list[dict]:
        # trying to figure out why this not working - tokenizer shape mismatch with multi-image inputs?
        # inputs=self.proc(text=self.tags, images=imgs, return_tensors="pt") 
        
        #gonn try Fixing the prompt batching layout for transformers 
        textBatch=[self.tags]*len(imgs)
        inputs=self.proc(text=textBatch,images=imgs,return_tensors="pt")
        
        processedInputs={}
        for k,v in inputs.items():
            if v.is_floating_point():
                processedInputs[k]=v.to(self.dev,self.dtype)
            else:
                processedInputs[k]=v.to(self.dev)
        inputs=processedInputs

        outputs=self.mod(**inputs)

        logits=outputs.logits.float()                  
        predBoxes=outputs.pred_boxes.float()          
        scoresRaw=logits.sigmoid().max(-1).values   

        out=[]
        for i,img in enumerate(imgs):
            # this line erroring, why? # w,h = img.box
            # PIL Image objects have .size, not .box
            w,h=img.size
            side=max(w,h)

            cx,cy,bw,bh=predBoxes[i].unbind(-1)
            xyxy=torch.stack([cx-bw/2,cy-bh/2,cx+bw/2,cy+bh/2],-1)*side

            scores,order=scoresRaw[i].topk(min(topK,scoresRaw.shape[1]))
            boxes=xyxy[order].cpu().numpy()
            boxes=np.stack(
                [boxes[:,0].clip(0,w),boxes[:,1].clip(0,h),boxes[:,2].clip(0,w),boxes[:,3].clip(0,h)],
                axis=-1,
            )
            out.append({"boxes":boxes.astype(np.float32),"scores":scores.cpu().numpy().astype(np.float32)})
        return out


# Need to do cropping next

def cropWithMargin(img:Image.Image,box,margin:float=BOX_MARGIN)->Image.Image:
    # will try unpacking bounding box coordinates safely into float values
    W,H=img.size
    x0,y0,x1,y1=[float(v) for v in box]
    mx,my=(x1-x0)*margin,(y1-y0)*margin
    padded=(max(0,x0-mx),max(0,y0-my),min(W,x1+mx),min(H,y1+my))
    if padded[2]-padded[0]<2 or padded[3]-padded[1]<2:   
        return img
    return img.crop(tuple(round(v) for v in padded))


def boxToArray(img:Image.Image,box,margin:float=BOX_MARGIN)->np.ndarray:
    return np.asarray(resize_center(cropWithMargin(img,box,margin),STORE_SIZE),dtype=np.uint8)


def photoToArray(img:Image.Image)->np.ndarray:
    return np.asarray(resize_center(img,STORE_SIZE),dtype=np.uint8)

# So it can run faster
def detectPhotos(photos:pd.DataFrame,finder:LeafFinder,root:Path=PLANTDOC_DIR,cacheName:str="owl_boxes",
                  batchSize:int=8,topK:int=MY_TOP_K,overwrite:bool=False)->dict:
    OUT_DIR.mkdir(exist_ok=True)
    myCache=OUT_DIR/f"{cacheName}.npz"
    keys=(photos["official"]+"/"+photos["filename"]).to_numpy()

    if myCache.exists():
        if not overwrite:
            saved=np.load(myCache,allow_pickle=True)
            if saved["keys"].tolist()==keys.tolist():
                loadedDict={}
                for k in saved.files:
                    loadedDict[k]=saved[k]
                return loadedDict

    from tqdm.auto import tqdm

    boxes=np.full((len(photos),topK,4),np.nan,dtype=np.float32)
    scores=np.full((len(photos),topK),np.nan,dtype=np.float32)
    rows=list(photos[["official","filename"]].itertuples(index=False))

    for start in tqdm(range(0,len(rows),batchSize),desc="scanning"):
        chunk=rows[start:start+batchSize]
        imgs=[open_rgb(local_path(root,off,fn)) for off,fn in chunk]
        for i,res in enumerate(finder.detect(imgs,topK)):
            k=len(res["scores"])
            boxes[start+i,:k],scores[start+i,:k]=res["boxes"],res["scores"]

    np.savez_compressed(myCache,keys=keys,boxes=boxes,scores=scores)
    return {"keys":keys,"boxes":boxes,"scores":scores}

def detectFiles(paths:list[Path],finder:LeafFinder,batchSize:int=8,topK:int=MY_TOP_K)->dict:
    boxes=np.full((len(paths),topK,4),np.nan,dtype=np.float32)
    scores=np.full((len(paths),topK),np.nan,dtype=np.float32)
    for start in range(0,len(paths),batchSize):
        imgs=[open_rgb(p) for p in paths[start:start+batchSize]]
        for i,res in enumerate(finder.detect(imgs,topK)):
            k=len(res["scores"])
            boxes[start+i,:k],scores[start+i,:k]=res["boxes"],res["scores"]
    return {"keys":np.array([p.name for p in paths],dtype=object),"boxes":boxes,"scores":scores}


