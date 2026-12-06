"""Leaf finder: OWLv2 as published, prompted for a leaf. Returns its best box and score."""
import torch
from transformers import AutoProcessor, Owlv2ForObjectDetection

FINDER_ID = "google/owlv2-base-patch16-ensemble"
FINDER_PROMPTS = ["a photo of a leaf", "a tomato leaf"]
FINDER_MIN_SCORE = 0.10


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Finder:
    def __init__(self, device=None):
        self.device = device or pick_device()
        self.processor = AutoProcessor.from_pretrained(FINDER_ID)
        self.model = Owlv2ForObjectDetection.from_pretrained(FINDER_ID).to(self.device).eval()

    @torch.no_grad()
    def __call__(self, image):
        """Best box [x0, y0, x1, y1] in pixels and its score, or (None, 0.0) when none passes."""
        inputs = self.processor(text=[FINDER_PROMPTS], images=image, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        size = torch.tensor([[image.height, image.width]], device=self.device)
        found = self.processor.post_process_grounded_object_detection(
            outputs, target_sizes=size, threshold=FINDER_MIN_SCORE, text_labels=[FINDER_PROMPTS]
        )[0]
        if len(found["scores"]) == 0:
            return None, 0.0
        best = int(found["scores"].argmax())
        box = [round(float(v), 1) for v in found["boxes"][best].cpu()]
        return box, round(float(found["scores"][best]), 4)
