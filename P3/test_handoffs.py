import sys
import traceback
import numpy as np
import torch
from finder import PLANTDOC_DIR, boxToArray, local_path, open_rgb, photoToArray
from classifier import model as p2_model
from classifier import plantdoc
from classifier.config import CLASS_NAMES, NUM_CLASSES
from pipeline import Pipeline

appCache = {}

def fetchDevPhoto():
    if "cachedPhotoTuple" not in appCache:
        tmp_a, plantPhotos = plantdoc.load_or_make_split(plantdoc.download())
        row_target = plantPhotos[(plantPhotos["split"] == "dev") & ~plantPhotos["mixed"]].iloc[0]
        appCache["cachedPhotoTuple"] = (row_target["official"], row_target["filename"], open_rgb(local_path(PLANTDOC_DIR, row_target["official"], row_target["filename"])))
    return appCache["cachedPhotoTuple"]

def fetchPipeline():
    if "mainPipe" not in appCache:
        appCache["mainPipe"] = Pipeline()
    return appCache["mainPipe"]

def test_usable_runs_classifier():
    _, _, img = fetchDevPhoto()
    pipe = fetchPipeline()
    old_cutoff = pipe.cutoff
    pipe.cutoff = 0.0
    try:
        res = pipe.run(img)
    finally:
        pipe.cutoff = old_cutoff
    assert res.usable and res.logits.shape == (NUM_CLASSES,) and abs(float(res.probs.sum()) - 1) < 1e-5

def test_finder_output():
    _, _, sampleImage = fetchDevPhoto()
    detectionResult = fetchPipeline().finder.detect([sampleImage], topK=5)[0]
    boxList, scoreList = detectionResult["boxes"], detectionResult["scores"]
    assert boxList.shape == (5, 4) and scoreList.shape == (5,)
    assert np.all(np.diff(scoreList) <= 1e-7)                                   
    # boxes can run past the photo edge, but each one must be well formed and overlap the photo
    assert np.all(boxList[:, 0] < boxList[:, 2]) and np.all(boxList[:, 1] < boxList[:, 3])
    assert np.all(boxList[:, 0] < sampleImage.width) and np.all(boxList[:, 2] > 0)
    assert np.all(boxList[:, 1] < sampleImage.height) and np.all(boxList[:, 3] > 0)

def test_array_format():
    _, _, sampleImage = fetchDevPhoto()
    arraysToTest = [
        photoToArray(sampleImage),
        boxToArray(sampleImage, [10, 10, sampleImage.width // 2, sampleImage.height // 2])
    ]
    for currentArray in arraysToTest:
        assert currentArray.shape == (256, 256, 3) and currentArray.dtype == np.uint8
        processedTensor = p2_model.center_crop(torch.from_numpy(currentArray)[None])
        assert tuple(processedTensor.shape) == (1, 224, 224, 3)

def test_matches_p2_preprocessing():
    officialName, fileName, sampleImage = fetchDevPhoto()
    assert np.array_equal(photoToArray(sampleImage), plantdoc.load_photo(PLANTDOC_DIR, officialName, fileName))

def test_logits():
    _, _, sampleImage = fetchDevPhoto()
    predictedLogits = p2_model.predict_logits(fetchPipeline().classifier, photoToArray(sampleImage)[None], 1, fetchPipeline().device)
    assert predictedLogits.shape == (1, NUM_CLASSES) and np.isfinite(predictedLogits).all()
    loadedCheckpoint = torch.load(fetchPipeline().checkpoint, map_location="cpu", weights_only=False)
    assert list(loadedCheckpoint["class_names"]) == CLASS_NAMES # matches P2 class order (don't break this)


def test_retake_skips_classifier():
    _, _, sampleImage = fetchDevPhoto()
    currentPipeline = fetchPipeline()
    previousCutoff, currentPipeline.cutoff = currentPipeline.cutoff, 1.0
    try:
        runResult = currentPipeline.run(sampleImage)
    finally:
        currentPipeline.cutoff = previousCutoff
    assert not runResult.usable and runResult.logits is None and runResult.probs is None

def test_p4_hooks():
    _, _, sampleImage = fetchDevPhoto()
    currentPipeline, hookTracker = fetchPipeline(), {}
    originalHooks = (currentPipeline.gate, currentPipeline.writer, currentPipeline.cutoff)
    currentPipeline.gate = lambda logVal, useVal: hookTracker.update(gate=(logVal, useVal)) or "decision"
    currentPipeline.writer = lambda decVal: hookTracker.update(writer=decVal) or "advice"
    try:
        currentPipeline.cutoff = 0.0
        currentPipeline.run(sampleImage)
        assert hookTracker["gate"][0].shape == (NUM_CLASSES,) and hookTracker["gate"][1] is True and hookTracker["writer"] == "decision"
        currentPipeline.cutoff = 1.0
        currentPipeline.run(sampleImage)
        assert hookTracker["gate"] == (None, False)
    finally:
        currentPipeline.gate, currentPipeline.writer, currentPipeline.cutoff = originalHooks


if __name__ == "__main__":
    failedTestCount = 0
    discoveredFunctions = [item for item in sorted(globals().items()) if item[0].startswith("test_") and callable(item[1])]
    
    for funcName, targetFunc in discoveredFunctions:
        try:
            targetFunc()
            print("successfully passed test:", funcName)
        except Exception:
            failedTestCount += 1
            print("failed running test:", funcName)
            traceback.print_exc()
            
    sys.exit(1 if failedTestCount else 0)