"""The whole Leaf Doctor pipeline for one photo (finder, classifier, gate, advice, answerer),
keeping every stage's output for the trace."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from answerer import QAWriter, checked_answer, class_context, qa_messages
from gate import Gate, average_views
from labels import CLASSES, DISPLAY, P2_TO_P4
from passages import load_passages

HERE = Path(__file__).parent
ADAPTER = HERE / "qa" / "writer_lora"

# Stage 1 is P3's leaf finder, run with the prompts, score floor, unclipped boxes and float32
# scores the gate was fitted on. P3/finder.py is loaded by path, because P3 also has a pipeline.py.
FINDER_PROMPTS = ["a photo of a leaf", "a tomato leaf"]
FINDER_MIN_SCORE = 0.10
_spec = importlib.util.spec_from_file_location("p3_finder", Path(__file__).resolve().parents[1] / "P3" / "finder.py")
p3_finder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p3_finder)

# Stage 2 is P2's classifier, used as trained.
P2_DIR = HERE.parent / "P2"
if str(P2_DIR) not in sys.path:
    sys.path.append(str(P2_DIR))
from classifier.config import ARMS, CLASS_NAMES, SEEDS  # noqa: E402,F401
from classifier.model import load, predict_logits  # noqa: E402
from classifier.plantdoc import local_path  # noqa: E402

assert [P2_TO_P4[name] for name in CLASS_NAMES] == CLASSES, "P2 and P4 class order differ"


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Finder:
    """P3's finder with P4's prompts, unclipped boxes and float32 scores."""

    def __init__(self, device=None):
        self.device = device or pick_device()
        # P3 loads OWLv2 in float16 on CUDA, but the gate was fitted on float32 scores.
        # So load it in float32 on the CPU, then move it to the device.
        self.p3 = p3_finder.LeafFinder("cpu", prompts=FINDER_PROMPTS)
        self.p3.dev = torch.device(self.device)
        self.p3.mod = self.p3.mod.to(self.p3.dev)

    def __call__(self, image):
        """Best box [x0, y0, x1, y1] in pixels and its score, or (None, 0.0) when none passes."""
        found = self.p3.detect([image], topK=1, clip=False)[0]
        score = float(found["scores"][0])
        if score <= FINDER_MIN_SCORE:
            return None, 0.0
        box = [round(float(v), 1) for v in found["boxes"][0]]
        return box, round(score, 4)


def group_key(gate, index):
    members = gate.groups[index] if gate.groups else [index]
    return "+".join(CLASSES[c] for c in members)


def group_name(gate, index):
    members = gate.groups[index] if gate.groups else [index]
    return " or ".join(DISPLAY[CLASSES[c]] for c in members)


def load_model(runs, arm, seed, device):
    return load(Path(runs) / arm / f"seed{seed}" / "model.pt", device)


def logits(model, images, device):
    """P2's raw logits, shape (len(images), 8), for PIL RGB images."""
    pixels = np.stack([p3_finder.photoToArray(image) for image in images])
    return predict_logits(model, pixels, batch_size=32, device=device)


def photo_file(root, key):
    """Where P2's download puts a PlantDoc photo, from its key "TRAIN/<file name>"."""
    official, filename = key.split("/", 1)
    return local_path(Path(root), official, filename)


def run_members(run):
    """The P2 runs behind a gate run: one seed ("change_seed0") or all three ("change_ensemble")."""
    arm, which = run.split("_", 1)
    seeds = SEEDS if which == "ensemble" else [int(which.removeprefix("seed"))]
    return [(arm, seed) for seed in seeds]


class LeafDoctor:
    def __init__(self, runs, run="change_ensemble", device=None, finder=None):
        """`runs` is P2's runs folder ({arm}/seed{n}/model.pt). `finder` maps a PIL image to (box,
        score) and defaults to P3's finder with the gate's settings."""
        self.device = device or pick_device()
        settings = json.loads((HERE / "gate.json").read_text())
        self.views = settings["views"]
        self.gate = Gate(**settings["runs"][run])
        self.advice = json.loads((HERE / "results" / "advice_table.json").read_text())
        self.find_leaf = finder or Finder(self.device)
        self.models = [load_model(runs, arm, seed, self.device) for arm, seed in run_members(run)]
        self.writer = None

    def classify(self, views):
        """Average log-probabilities of every model on every view, shape (1, 8)."""
        outputs = [logits(model, views, self.device) for model in self.models]
        return average_views([out[i:i + 1] for out in outputs for i in range(len(views))])

    def diagnose(self, image):
        """Run all four stages on an RGB PIL image and return the trace."""
        image = image.convert("RGB")
        box, score = self.find_leaf(image)
        crop = p3_finder.cropWithMargin(image, box) if box is not None else image
        log_probs = self.classify([crop if view == "finder_box" else image for view in self.views])

        routes, first, second, probs = self.gate.route(log_probs, [score])
        route = routes[0]
        top = [int(first[0]), int(second[0])]
        trace = {
            "stage1_finder": {"box": box, "score": score, "retake_below": round(self.gate.retake_below, 4)},
            "stage2_classifier": {"network": "EfficientNet-B0 (P2)", "models": len(self.models),
                                  "views": self.views if box is not None else ["whole", "whole"],
                                  "log_probabilities": [round(float(v), 3) for v in log_probs[0]]},
            "stage3_gate": {
                "temperature": round(self.gate.temperature, 3),
                "probabilities": {group_key(self.gate, i): round(float(p), 3) for i, p in enumerate(probs[0])},
                "advise_at": round(self.gate.advise_at, 3),
                "ask_at": round(self.gate.ask_at, 3),
                "route": route,
                "candidates": [group_key(self.gate, i) for i in top],
            },
        }
        trace["stage4_advice"] = self.advice_for(route, top)
        trace["route"] = trace["stage4_advice"]["route"]
        return trace

    def answer(self, question, key):
        """Answer the gardener's own question about class `key` from its fact sheet. A merged class
        answers from each disease's sheet separately."""
        if self.writer is None:
            self.writer = QAWriter(ADAPTER, self.device)
        passages = load_passages()
        by_class = []
        for member in key.split("+"):
            title, disease, sentences = class_context(passages, member)
            raw = self.writer.generate(qa_messages(title, disease, sentences, question))
            result = checked_answer(raw, sentences)
            answered = not result["refused"] and bool(result["parts"])
            by_class.append({"class": member, "name": DISPLAY[member], "answered": answered,
                             "raw": raw, "parts": result["parts"] if answered else []})
        clinic = self.advice["clinic"]
        message = (f"The fact sheet does not answer this. The {clinic['name']} can help "
                   f"({clinic['contact']}, {clinic['url']}).")
        return {"answered": any(c["answered"] for c in by_class), "by_class": by_class, "message": message}

    def advice_for(self, route, top):
        clinic = self.advice["clinic"]
        refer = {"route": "refer", "message": f"Send a sample to the {clinic['name']} "
                 f"({clinic['contact']}, {clinic['url']}).", "url": clinic["url"]}
        if route == "retake":
            return {"route": "retake", "message": "No tomato leaf was found clearly. Take a closer, "
                    "well-lit photo of one leaf, filling most of the frame."}
        if route == "advise":
            key = group_key(self.gate, top[0])
            card = self.advice["care"][key]
            # A merged class shows each member's card in its own section.
            members = card.get("sections", [key])
            sections = [{"name": self.advice["care"][m]["name"], "steps": self.advice["care"][m]["steps"],
                         "warnings": self.advice["care"][m]["warnings"]} for m in members]
            return {"route": "advise", "class": key, "name": card["name"], "sections": sections,
                    "sources": card["sources"]}
        if route == "ask":
            pair = [group_key(self.gate, i) for i in top]
            question = self.find_question(pair)
            if question is None or not question["asked"]:
                return refer
            return {"route": "ask", "question": question,
                    "answers": {"A": question["choices"]["A"]["leads_to"],
                                "B": question["choices"]["B"]["leads_to"], "not sure": "refer"}}
        return refer

    def find_question(self, pair):
        for question in self.advice["questions"]:
            if set(question["pair"]) == set(pair):
                return question
        return None


def open_photo(path, apply_exif=False):
    """Development photos keep their stored pixel grid, as P2's classifier saw them."""
    image = Image.open(path)
    if apply_exif:
        from PIL import ImageOps
        image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


def top_classes(trace, count=3):
    probabilities = trace["stage3_gate"]["probabilities"]
    return sorted(probabilities.items(), key=lambda item: -item[1])[:count]

