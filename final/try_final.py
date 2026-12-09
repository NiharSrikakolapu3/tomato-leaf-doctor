"""Run photos through the whole Leaf Doctor system (final_pipeline.py) and save every stage's output.

Your own photos:
    python final/try_final.py --runs WORK/P2/runs leaf.jpg [--question "Can I compost the plants?"]

P2's 110 scored development photos, checked against P4's pipeline (P4/results/dev_traces.json):
    python final/try_final.py --runs WORK/P2/runs --dev PHOTOS

`WORK/P2/runs` holds P2's six trained runs (see the README). `PHOTOS` is P2's PlantDoc download
folder. Traces go to --out (default final/my_traces.json) or, with --dev, final/dev_traces.json.
The report's example is final/traces.json, written with --out final/traces.json (see the README).
"""
import argparse
import csv
import json
from pathlib import Path

from final_pipeline import FINAL, ROOT, FinalLeafDoctor, open_photo, top_classes
from p2_classifier import P2_TO_P4, photo_file


def dev_photos():
    """P2's development photos with one label per photo, the 110 the gate was fitted on."""
    with open(ROOT / "P2" / "splits" / "pd-split.csv") as handle:
        rows = [r for r in csv.DictReader(handle) if r["split"] == "dev" and r["mixed"] == "False"]
    return [(f"{r['official']}/{r['filename']}", P2_TO_P4[r["class_name"]]) for r in rows]


def show_answer(doctor, trace, question):
    advice = trace["stage4_advice"]
    if advice["route"] != "advise":
        print("  (questions are answered after a diagnosis, this photo was not advised)")
        return
    reply = doctor.answer(question, advice["class"])
    trace["question"] = {"asked": question, **reply}
    for part in reply["by_class"]:
        text = " ".join(p["shown"] for p in part["parts"]) if part["answered"] else reply["message"]
        print(f"  {part['name']}: {text}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("photos", nargs="*", type=Path)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--run", default="change_ensemble")
    parser.add_argument("--dev", type=Path, metavar="PHOTOS")
    parser.add_argument("--question")
    parser.add_argument("--out", type=Path, default=FINAL / "my_traces.json",
                        help="where photo mode saves the traces (final/traces.json is the report's example)")
    args = parser.parse_args()
    if not args.photos and not args.dev:
        raise SystemExit("give photos, or --dev PHOTOS")

    doctor = FinalLeafDoctor(args.runs, args.run)
    traces = []
    if args.dev:
        p4_routes = {t["photo"]: t["route"] for t in
                     json.loads((ROOT / "P4" / "results" / "dev_traces.json").read_text())["traces"]}
        for key, truth in dev_photos():
            trace = doctor.diagnose(open_photo(photo_file(args.dev, key)))
            trace.update(photo=key, true_class=truth, p4_pipeline_route=p4_routes[key])
            traces.append(trace)
            print(f"{key}: {trace['route']} (true {truth})", flush=True)
        routes = [t["route"] for t in traces]
        summary = {"run": args.run, "photos": len(traces),
                   "routes": {r: routes.count(r) for r in ("retake", "advise", "ask", "refer")},
                   "same_route_as_p4_pipeline": sum(t["route"] == t["p4_pipeline_route"] for t in traces)}
        print(json.dumps(summary, indent=2))
        out = FINAL / "dev_traces.json"
        out.write_text(json.dumps({"summary": summary, "traces": traces}, indent=1, ensure_ascii=False) + "\n")
    else:
        for path in args.photos:
            trace = doctor.diagnose(open_photo(path, apply_exif=True))
            trace["photo"] = path.name
            print(f"{path.name}: {trace['route']}, top classes {top_classes(trace)}")
            if args.question:
                show_answer(doctor, trace, args.question)
            traces.append(trace)
        out = args.out.resolve()
        out.write_text(json.dumps(traces, indent=1, ensure_ascii=False) + "\n")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
