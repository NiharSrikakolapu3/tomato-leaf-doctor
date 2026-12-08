from __future__ import annotations

import numpy as np
import pandas as pd
from evaluate import pickScoreCutoff
from finder import OUT_DIR, P3_DIR, LeafFinder, detectFiles

nonleafDir=P3_DIR/"nonleaf_photos"
imgExts={".jpg",".jpeg",".png",".webp"}


def main()->None:
    devFile=OUT_DIR/"owl_dev.npz"
    if not devFile.exists():
        raise SystemExit("run evaluate.py --skip-roles first")
    devScores=np.load(devFile,allow_pickle=True)["scores"][:,0]

    files=sorted(p for p in nonleafDir.iterdir() if p.suffix.lower() in imgExts)
    if not files:
        raise SystemExit(f"no images in {nonleafDir}")

    detections=detectFiles(files,LeafFinder())
    nlScores=detections["scores"][:,0]

    cutoff=pickScoreCutoff(devScores)
    # sorting ascending so lowest-scoring nonleaf images show up first
    table=pd.DataFrame({
        "file":detections["keys"],
        "top_score":nlScores.round(4),
        "rejected":nlScores<cutoff,
    }).sort_values("top_score")
    table.to_csv(OUT_DIR/"nonleaf_scores.csv",index=False)
    print(table.to_string(index=False))

    print(f"\ncutoff {cutoff:.4f} (filters {(devScores<cutoff).mean():.1%} dev photos)")
    print(f"caught {(nlScores<cutoff).sum()}/{len(nlScores)} nonleaf photos for retake")

    auroc=float((devScores[:,None]>nlScores[None,:]).mean()+0.5*(devScores[:,None]==nlScores[None,:]).mean())
    print(f"AUROC {auroc:.2f}")

    print("\ntighter cutoffs:")
    for target in (0.5,0.8,0.9):
        thr=float(np.quantile(nlScores,target))+1e-6
        print(f"  block {target:.0%} junk at {thr:.4f} -> drops {(devScores<thr).mean():.0%} dev leaves")


if __name__=="__main__":
    main()