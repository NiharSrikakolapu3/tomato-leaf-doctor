"""Collect the training sheets: UW Plant Disease Facts about diseases other than ours.

UW sheets use the same question headings: "What is X?", "What does X look like?", "Where does
X come from?", then one or two care questions ("How do I save ...", "How can I prevent ...")
up to "For more information". The symptom and care sections are cut from those headings and
split into sentences the same way as the tomato sheets. The sheets the app itself answers
from, and their close relatives, are left out so the tomato test stays unseen.

The text is copyrighted, so it is cached in P4/.cache/training_sheets.json (git-ignored).

Usage:
    python qa/sheets.py
"""
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from passages import HEADING_TAGS, fetch, keep_block, page_blocks, split_sentences

LISTING = "https://pddc.wisc.edu/fact-sheet-listing-all/"
SHEET_LINK = re.compile(r'href="(https://pddc\.wisc\.edu/20\d\d/\d\d/\d\d/([^/"]+)/)"')
# The app's own sheets and their tomato relatives.
HELD_OUT = {"early-blight", "late-blight", "late-blight-spanish", "septoria-leaf-spot",
            "bacterial-spot-tomato", "bacterial-speck-tomato", "tobacco-mosaic"}
MIN_CARE_SENTENCES = 3
OUT = Path(__file__).resolve().parents[1] / ".cache" / "training_sheets.json"


def sentences_between(blocks, begin, end):
    sentences = []
    for tag, text in blocks[begin + 1:end]:
        if tag not in HEADING_TAGS and keep_block(tag, text):
            sentences.extend(split_sentences(text))
    return sentences


def read_sheet(url):
    """{"title", "url", "symptoms", "care"}, or None when the sheet lacks the usual headings."""
    blocks = page_blocks(fetch(url))
    headings = [(i, text) for i, (tag, text) in enumerate(blocks) if tag in HEADING_TAGS]
    position = {}
    for order, (i, text) in enumerate(headings):
        for key, start in (("what", "What is "), ("looks", "What does "), ("from", "Where does "),
                           ("more", "For more information")):
            if text.startswith(start) and key not in position:
                position[key] = order
    if not {"what", "looks", "from", "more"} <= position.keys() or position["from"] + 1 >= position["more"]:
        return None
    name = headings[position["what"]][1].removeprefix("What is ").rstrip("?").strip()
    symptoms = sentences_between(blocks, headings[position["looks"]][0], headings[position["looks"] + 1][0])
    # Care runs from the heading after "Where does ... come from?" to "For more information".
    care_start = headings[position["from"] + 1][0]
    care = sentences_between(blocks, care_start, headings[position["more"]][0])
    if len(care) < MIN_CARE_SENTENCES:
        return None
    return {"title": name[:1].upper() + name[1:], "url": url, "symptoms": symptoms, "care": care}


def main():
    links = dict((slug, url) for url, slug in SHEET_LINK.findall(fetch(LISTING)))
    sheets, skipped = {}, []
    for slug, url in sorted(links.items()):
        if slug in HELD_OUT:
            skipped.append((slug, "held out"))
            continue
        sheet = read_sheet(url)
        if sheet is None:
            skipped.append((slug, "no care section"))
        else:
            sheets[slug] = sheet
        time.sleep(0.3)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(sheets, indent=1, ensure_ascii=False) + "\n")
    sentences = sum(len(s["symptoms"]) + len(s["care"]) for s in sheets.values())
    print(f"{len(sheets)} sheets kept, {sentences} sentences, {len(skipped)} skipped")
    for slug, why in skipped:
        print(f"  skipped {slug}: {why}")


if __name__ == "__main__":
    main()
