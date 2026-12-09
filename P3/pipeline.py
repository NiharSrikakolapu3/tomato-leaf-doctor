import argparse
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from finder import RETAKE_BELOW,LeafFinder,boxToArray,open_rgb,photoToArray
from classifier import model as p2_model
from classifier.config import CLASS_NAMES,RUNS_DIR
CUTOFF=RETAKE_BELOW
@dataclass
class Result:
    name:str
    box:np.ndarray
    score:float
    usable:bool
    model_input:np.ndarray=None
    logits:np.ndarray=None
    probs:np.ndarray=None
    gate_output:object=None
    advice:object=None

    def trace(self)->str:
        out=f"{self.name}: finder score {self.score:.4f}, box {np.round(self.box).astype(int).tolist()}"
        if not self.usable:
            return out+" -> RETAKE"
        top=", ".join(f"{CLASS_NAMES[i]} {self.probs[i]:.2f}" for i in np.argsort(-self.probs)[:3])
        return out+f"\n  classifier: {top}"+(f"\n  gate: {self.gate_output}" if self.gate_output is not None else "") \
            +(f"\n  advice: {self.advice}" if self.advice is not None else "")


class Pipeline:
    def __init__(self,mode="whole",cutoff=CUTOFF,gate=None,writer=None,checkpoint=None,device=None):
        self.device=device or("cuda" if torch.cuda.is_available() else "cpu")
        self.mode,self.cutoff,self.gate,self.writer=mode,cutoff,gate,writer
        self.finder=LeafFinder(self.device)
        self.checkpoint=Path(checkpoint or RUNS_DIR/"change"/"seed2"/"model.pt")
        self.classifier=p2_model.load(self.checkpoint,self.device)

    def run(self,photo,name=None)->Result:
        if not isinstance(photo,Image.Image):
            name,photo=name or Path(photo).name,open_rgb(Path(photo))

        found=self.finder.detect([photo],topK=1)[0]
        r=Result(name or "photo",found["boxes"][0],float(found["scores"][0]),False)
        r.usable=r.score>=self.cutoff

        if r.usable:
            r.model_input=boxToArray(photo,r.box) if self.mode=="crop" else photoToArray(photo)
            r.logits=p2_model.predict_logits(self.classifier,r.model_input.copy()[None],1,self.device)[0]
            e=np.exp(r.logits-r.logits.max())
            r.probs=e/e.sum()

        if self.gate:
            r.gate_output=self.gate(r.logits,r.usable)
            if self.writer and r.gate_output is not None:
                r.advice=self.writer(r.gate_output)
        return r

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("photos",nargs="+",type=Path)
    parser.add_argument("--mode",choices=["whole","crop"],default="whole")
    args=parser.parse_args()
    pipe=Pipeline(mode=args.mode)
    for path in args.photos:
        print(pipe.run(path).trace())