import importlib.util
import json
import sys
from pathlib import Path
import torch
from PIL import Image

finalDir=Path(__file__).resolve().parent
repoRoot=finalDir.parent
p3Dir=repoRoot/"P3"
p4Dir=repoRoot/"P4"
for candidate in (str(p4Dir),str(repoRoot/"P2")):
    if candidate not in sys.path:
        sys.path.insert(0,candidate)

from gate import Gate,average_views
from labels import CLASSES
from p2_classifier import NAME,SEEDS,crop_box,load_model,logits


def defaultDevice():
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends,"mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


spec=importlib.util.spec_from_file_location("p3_finder_mod",p3Dir/"finder.py")
p3FinderMod=importlib.util.module_from_spec(spec)
spec.loader.exec_module(p3FinderMod)
LeafFinderBase=p3FinderMod.LeafFinder


class LeafFinder(LeafFinderBase):
    def __call__(self,img:Image.Image):
        b=self.detect([img],topK=1)
        if not b or len(b[0]["scores"])==0:
            return None,0.0
        targetBox=b[0]["boxes"][0]
        targetScore=float(b[0]["scores"][0])
        return [round(float(v),1) for v in targetBox],round(targetScore,4)


def groupKey(gate,index):
    if gate.groups:
        members=gate.groups[index]
    else:
        members=[index]
    return "+".join(CLASSES[c] for c in members)


def runMembers(run):
    arm,which=run.split("_",1)
    if which=="ensemble":
        seeds=SEEDS
    else:
        seeds=[int(which.removeprefix("seed"))]
    return [(arm,seed) for seed in seeds]


class FinalLeafDoctor:
    def __init__(self,runs,run="change_ensemble",device=None,advicePath=None):
        if device:
            self.device=device
        else:
            self.device=defaultDevice()
        settings=json.loads((p4Dir/"gate.json").read_text())
        self.views=settings["views"]
        self.gate=Gate(**settings["runs"][run])
        if advicePath:
            tablePath=Path(advicePath)
        else:
            tablePath=p4Dir/"results"/"advice_table.json"
        self.advice=json.loads(tablePath.read_text())
        self.findLeaf=LeafFinder(str(self.device))
        self.models=[load_model(runs,arm,seed,self.device) for arm,seed in runMembers(run)]

    def classify(self,views):
        outputs=[logits(model,views,self.device) for model in self.models]
        return average_views([out[i:i+1] for out in outputs for i in range(len(views))])

    def diagnose(self,image):
        image=image.convert("RGB")
        box,score=self.findLeaf(image)
        if box is not None:
            crop=crop_box(image,box)
        else:
            crop=image
        viewList=[]
        for v in self.views:
            if v=="finder_box":
                viewList.append(crop)
            else:
                viewList.append(image)
        logProbs=self.classify(viewList)
        routes,first,second,probs=self.gate.route(logProbs,[score])
        route=routes[0]
        top=[int(first[0]),int(second[0])]
        if box is not None:
            usedViews=self.views
        else:
            usedViews=["whole","whole"]
        trace={
            "stage1_finder":{
                "box":box,
                "score":score,
                "retake_below":round(self.gate.retake_below,4),
            },
            "stage2_classifier":{
                "network":NAME,
                "models":len(self.models),
                "views":usedViews,
                "log_probabilities":[round(float(v),3) for v in logProbs[0]],
            },
            "stage3_gate":{
                "temperature":round(self.gate.temperature,3),
                "probabilities":{groupKey(self.gate,i):round(float(p),3) for i,p in enumerate(probs[0])},
                "advise_at":round(self.gate.advise_at,3),
                "ask_at":round(self.gate.ask_at,3),
                "route":route,
                "candidates":[groupKey(self.gate,i) for i in top],
            },
        }
        trace["stage4_advice"]=self.adviceFor(route,top)
        trace["route"]=trace["stage4_advice"]["route"]
        return trace

    def adviceFor(self,route,top):
        clinic=self.advice["clinic"]
        refer={
            "route":"refer",
            "message":f"Send sample to {clinic['name']}.",
            "url":clinic["url"],
        }
        if route=="retake":
            return {
                "route":"retake",
                "message":"Take closer, well-lit leaf photo.",
            }
        if route=="advise":
            key=groupKey(self.gate,top[0])
            card=self.advice["care"][key]
            members=card.get("sections",[key])
            sections=[
                {
                    "name":self.advice["care"][m]["name"],
                    "steps":self.advice["care"][m]["steps"],
                    "warnings":self.advice["care"][m]["warnings"],
                }
                for m in members
            ]
            return {
                "route":"advise",
                "class":key,
                "name":card["name"],
                "sections":sections,
                "sources":card["sources"],
            }
        if route=="ask":
            pair=[groupKey(self.gate,i) for i in top]
            for q in self.advice["questions"]:
                if set(q["pair"])==set(pair) and q["asked"]:
                    return {
                        "route":"ask",
                        "question":q,
                        "answers":{
                            "A":q["choices"]["A"]["leads_to"],
                            "B":q["choices"]["B"]["leads_to"],
                            "not sure":"refer",
                        },
                    }
        return refer

def openPhoto(path):
    return Image.open(path).convert("RGB")

def topClasses(trace,count=3):
    probabilities=trace["stage3_gate"]["probabilities"]
    return sorted(probabilities.items(),key=lambda item:-item[1])[:count]