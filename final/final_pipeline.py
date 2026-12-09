"""Leaf Doctor as one system: P3's leaf finder, P2's classifier, P4's gate, advice and answerer.

    1 leaf finder   P3's OWLv2 finder (P3/finder.py), frozen: best leaf box and its score
    2 classifier    P2's EfficientNet-B0, three trained copies of the change arm, each run on
                    the box and on the whole photo, log-probabilities averaged
    3 gate          P4's fitted temperature and thresholds (P4/gate.json): retake, advise,
                    ask or refer
    4 advice        P4's checked care cards and leaf-sign questions (P4/results/advice_table.json)
    5 questions     the gardener's own question, answered by P4's fine-tuned writer from the
                    diagnosed disease's fact sheet

The gate's retake cutoff was fitted on finder scores from P4's two prompts, and the final run
used them too, so P3's finder runs here with those prompts and the same 0.10 score floor.
With its own prompts its scores are lower, and about half the photos would be asked for a
retake. Everything after the finder is P4's pipeline (P4/pipeline.py), unchanged.
"""
import importlib.util
import sys
from pathlib import Path

import torch

FINAL = Path(__file__).resolve().parent
ROOT = FINAL.parent
for folder in (ROOT / "P4", ROOT / "P2"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from finder import FINDER_MIN_SCORE, FINDER_PROMPTS, pick_device  # noqa: E402  (P4/finder.py)
from pipeline import LeafDoctor, open_photo, top_classes  # noqa: E402,F401

# P3/finder.py is loaded by path, because P4 also has a module named finder.
_spec = importlib.util.spec_from_file_location("p3_finder", ROOT / "P3" / "finder.py")
p3_finder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p3_finder)


class P3LeafFinder:
    """P3's finder with the prompts and score floor the gate was fitted on. Returns (box, score)."""

    def __init__(self, device):
        # P3 loads OWLv2 in float16 on CUDA, but the gate was fitted on float32 scores.
        # So load it in float32 on the CPU, then move it to the device.
        self.finder = p3_finder.LeafFinder("cpu", prompts=FINDER_PROMPTS)
        self.finder.dev = torch.device(device)
        self.finder.mod = self.finder.mod.to(self.finder.dev)

    def __call__(self, image):
        found = self.finder.detect([image], topK=1)[0]
        score = float(found["scores"][0])
        if score <= FINDER_MIN_SCORE:
            return None, 0.0
        box = [round(float(v), 1) for v in found["boxes"][0]]
        return box, round(score, 4)


class FinalLeafDoctor(LeafDoctor):
    """P4's LeafDoctor with P3's finder as stage 1."""

    def __init__(self, runs, run="change_ensemble", device=None):
        device = device or pick_device()
        super().__init__(runs, run, device, finder=P3LeafFinder(device))
