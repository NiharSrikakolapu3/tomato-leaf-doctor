from __future__ import annotations
from finder import OUT_DIR, P3_DIR, LeafFinder, detectFiles
from evaluate import pickScoreCutoff
import numpy as np
import pandas as pd

NONLEAF_DIR=P3_DIR/"nonleaf_photos"
EXTS={".jpg", ".jpeg", ".png", ".webp"}

def main() -> None :
    devPath = OUT_DIR / "owl_dev.npz"
    if not devPath.exists():
        raise SystemExit("missing owl_dev.npz - run `python evaluate.py --skip-roles` first")
    devScores = np.load(devPath, allow_pickle=True)["scores"][:, 0]

    fileList = sorted(p for p in NONLEAF_DIR.iterdir() if p.suffix.lower() in EXTS)
    if not fileList:
        raise SystemExit(f"no images found in {NONLEAF_DIR}")

    res=detectFiles(fileList,LeafFinder())
    nlScores=res["scores"][:,0]

    cutoffVal = pickScoreCutoff(devScores)
    scoreTable = pd.DataFrame({"file": res["keys"], "top_score": nlScores.round(4), "rejected": nlScores < cutoffVal}).sort_values("top_score")
    scoreTable.to_csv(OUT_DIR / "nonleaf_scores.csv", index=False)
    print(scoreTable.to_string(index=False))

    print(f"\nI got cutoff {cutoffVal:.4f} (filters {(devScores < cutoffVal).mean():.1%} dev photos)")
    print(f"I found {(nlScores < cutoffVal).sum()}/{len(nlScores)} junk photos caught for retakes")

    aurocVal = float((devScores[:, None] > nlScores[None, :]).mean() + 0.5 * (devScores[:, None] == nlScores[None, :]).mean())
    print(f"I measured AUROC at {aurocVal:.2f} (1.0 = perfect separation)")

    print("\nI ran tighter threshold targets:")
    for target in (0.5, 0.8, 0.9):
        c = float(np.quantile(nlScores, target)) + 1e-6
        print(f"  - Block {target:.0%} junk at {c:.4f}: I catch {(devScores < c).mean():.0%} leaves")

if __name__ == "__main__":
    main()