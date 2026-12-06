"""P2's trained classifier, loaded and fed the way P2's own evaluation does it.

P4 imports P2's code from P2/classifier instead of copying it, so the gate always sees the
same preprocessing P2 trained and scored with: short side to 256, center 256 square, then
the center 224 crop inside P2's predict_logits.

P2's runs live in a folder laid out as {arm}/seed{n}/model.pt, with arm baseline (lab photos
only) or change (lab photos and real garden crops).
"""
import sys
from pathlib import Path

import numpy as np

P2_DIR = Path(__file__).resolve().parents[1] / "P2"
if str(P2_DIR) not in sys.path:
    sys.path.append(str(P2_DIR))

from classifier.config import CLASS_NAMES as P2_CLASSES  # noqa: E402
from classifier.data import resize_center  # noqa: E402
from classifier.model import load, predict_logits  # noqa: E402
from classifier.plantdoc import BOX_MARGIN, local_path  # noqa: E402

from labels import CLASSES  # noqa: E402

ARMS = ("baseline", "change")
SEEDS = (0, 1, 2)
NAME = "EfficientNet-B0 (P2)"

# P2 spells the same 8 classes differently, in the same order.
P2_TO_P4 = {
    "bacterial-spot": "bacterial_spot",
    "early-blight": "early_blight",
    "late-blight": "late_blight",
    "leaf-mold": "leaf_mold",
    "septoria": "septoria_leaf_spot",
    "mosaic-virus": "mosaic_virus",
    "yellow-leaf-curl": "yellow_leaf_curl_virus",
    "healthy": "healthy",
}
assert [P2_TO_P4[name] for name in P2_CLASSES] == CLASSES, "P2 and P4 class order differ"


def weights_path(runs, arm, seed):
    return Path(runs) / arm / f"seed{seed}" / "model.pt"


def load_model(runs, arm, seed, device):
    return load(weights_path(runs, arm, seed), device)


def crop_box(image, box, margin=BOX_MARGIN):
    """A finder box plus P2's 10% margin, cut the way P2 cuts its labeled boxes."""
    x0, y0, x1, y1 = box
    margin_x = (x1 - x0) * margin
    margin_y = (y1 - y0) * margin
    width, height = image.size
    edges = (max(0, x0 - margin_x), max(0, y0 - margin_y),
             min(width, x1 + margin_x), min(height, y1 + margin_y))
    if edges[2] - edges[0] < 2 or edges[3] - edges[1] < 2:
        return image
    return image.crop(tuple(round(v) for v in edges))


def logits(model, images, device):
    """Raw logits, shape (len(images), 8), for PIL RGB images."""
    pixels = np.stack([np.asarray(resize_center(image), dtype=np.uint8) for image in images])
    return predict_logits(model, pixels, batch_size=32, device=device)


def photo_file(root, key):
    """Where P2's download puts a PlantDoc photo, from its key "TRAIN/<file name>"."""
    official, filename = key.split("/", 1)
    return local_path(Path(root), official, filename)
