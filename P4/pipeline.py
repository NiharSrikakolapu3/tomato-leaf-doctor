"""The whole Leaf Doctor pipeline for one photo, with every stage's output kept for the trace.

    1 leaf finder   OWLv2, frozen: best "tomato leaf" box and its score, or a retake request
    2 classifier    P2's EfficientNet-B0, three seeds of the change arm, each on the box and
                    on the whole photo: the six log-probabilities averaged
    3 gate          fitted temperature and thresholds (gate.json): advise, ask or refer
    4 advice        the checked advice table the fine-tuned writer built (results/advice_table.json)
    5 questions     the gardener's own question, answered by the fine-tuned writer from the
                    diagnosed class's sheet (answerer.py), on request

The care cards and the look-at-the-leaf questions are written offline (build_advice.py).
Answers to the gardener's own questions are written live. Both only show text that passed
the step-to-source check or is quoted from the sheet.
"""
import json
from pathlib import Path

from PIL import Image

from answerer import QAWriter, checked_answer, class_context, qa_messages
from finder import Finder, pick_device
from gate import Gate, average_views
from labels import CLASSES, DISPLAY
from p2_classifier import NAME, SEEDS, crop_box, load_model, logits
from passages import load_passages

HERE = Path(__file__).parent
ADAPTER = HERE / "qa" / "writer_lora"


def group_key(gate, index):
    members = gate.groups[index] if gate.groups else [index]
    return "+".join(CLASSES[c] for c in members)


def group_name(gate, index):
    members = gate.groups[index] if gate.groups else [index]
    return " or ".join(DISPLAY[CLASSES[c]] for c in members)


def run_members(run):
    """The P2 runs behind a gate run: one seed ("change_seed0") or all three ("change_ensemble")."""
    arm, which = run.split("_", 1)
    seeds = SEEDS if which == "ensemble" else [int(which.removeprefix("seed"))]
    return [(arm, seed) for seed in seeds]


class LeafDoctor:
    def __init__(self, runs, run="change_ensemble", device=None, finder=None):
        """`runs` is P2's runs folder, laid out as {arm}/seed{n}/model.pt.

        `finder` maps a PIL image to (box, score). The default is P4's OWLv2 finder.
        """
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
        crop = crop_box(image, box) if box is not None else image
        log_probs = self.classify([crop if view == "finder_box" else image for view in self.views])

        routes, first, second, probs = self.gate.route(log_probs, [score])
        route = routes[0]
        top = [int(first[0]), int(second[0])]
        trace = {
            "stage1_finder": {"box": box, "score": score, "retake_below": round(self.gate.retake_below, 4)},
            "stage2_classifier": {"network": NAME, "models": len(self.models),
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
        """The gardener's own question about class `key`.

        For merged classes ("early_blight+septoria_leaf_spot") each disease's sheet answers on
        its own, the way the writer was trained and tested, and both answers are shown.
        Returns {"answered", "by_class": [{"class", "name", "answered", "raw", "parts"}], "message"}.
        """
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

