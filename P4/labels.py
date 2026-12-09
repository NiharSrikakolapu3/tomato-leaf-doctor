"""Class order shared with the classifier, and the names a gardener reads."""

# Same order as the classifier's 8 outputs.
CLASSES = [
    "bacterial_spot",
    "early_blight",
    "late_blight",
    "leaf_mold",
    "septoria_leaf_spot",
    "mosaic_virus",
    "yellow_leaf_curl_virus",
    "healthy",
]

# P2's spelling of the same 8 classes.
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

DISPLAY = {
    "bacterial_spot": "bacterial spot",
    "early_blight": "early blight",
    "late_blight": "late blight",
    "leaf_mold": "leaf mold",
    "septoria_leaf_spot": "Septoria leaf spot",
    "mosaic_virus": "mosaic virus",
    "yellow_leaf_curl_virus": "tomato yellow leaf curl virus",
    "healthy": "no disease (healthy)",
}

DISEASES = [c for c in CLASSES if c != "healthy"]
