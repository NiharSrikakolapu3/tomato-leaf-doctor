"""Gradio demo: upload a tomato leaf photo, see each stage, and get the triage decision.

Usage:
    python demo.py --runs P2_RUNS [--examples DIR] [--share]
In Colab, --share prints a public link.
"""
import argparse
import sys
from pathlib import Path

import gradio as gr
from PIL import ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from pipeline import LeafDoctor, top_classes

ROUTE_TITLES = {
    "advise": "Advice",
    "ask": "One question first",
    "refer": "Ask the clinic",
    "retake": "Please retake the photo",
}


def draw_box(image, box):
    shown = image.copy()
    if box:
        ImageDraw.Draw(shown).rectangle(box, outline=(255, 64, 32), width=max(3, image.width // 150))
    return shown


def care_markdown(card):
    lines = [f"### Likely: {card['name']}"]
    several = len(card["sections"]) > 1
    for section in card["sections"]:
        heading = f"Care steps if it is {section['name']}" if several else "Care steps"
        lines += ["", f"**{heading}**", ""]
        for number, step in enumerate(section["steps"], 1):
            note = " *(quoted from the fact sheet)*" if step["quoted"] else ""
            lines.append(f"{number}. {step['shown']}{note}")
        if section["warnings"]:
            lines += ["", "**Warnings from the fact sheet**", ""]
            lines += [f"- {w['shown']}" for w in section["warnings"]]
    lines += ["", "Sources: " + ", ".join(f"[{s['title']}]({s['url']})" for s in card["sources"])]
    return "\n".join(lines)


def advice_markdown(doctor, advice):
    route = advice["route"]
    if route == "advise":
        return care_markdown(advice)
    if route == "ask":
        question = advice["question"]
        a = question["choices"]["A"]["shown"]
        b = question["choices"]["B"]["shown"]
        return f"### {question['stem']}\n\n**A.** {a}\n\n**B.** {b}\n\nPick an answer below."
    return f"### {ROUTE_TITLES[route]}\n\n{advice['message']}"


def answer_markdown(result):
    if not result["answered"]:
        return result["message"]
    lines = []
    several = len(result["by_class"]) > 1
    for found in result["by_class"]:
        if several:
            lines.append(f"**If it is {found['name']}:**")
        if not found["answered"]:
            lines.append("The fact sheet does not answer this.")
        for part in found["parts"]:
            note = " *(quoted from the fact sheet)*" if part["quoted"] else ""
            lines.append(f"{part['shown']}{note}")
    return "\n\n".join(lines)


def build(doctor, examples):
    hidden = gr.update(visible=False)

    def run(image):
        if image is None:
            return None, {}, "Upload a photo first.", None, gr.update(visible=False, value=None), None, hidden, ""
        trace = doctor.diagnose(image)
        box = trace["stage1_finder"]["box"]
        scores = dict(top_classes(trace, 3))
        text = advice_markdown(doctor, trace["stage4_advice"])
        asking = trace["route"] == "ask"
        key = trace["stage4_advice"].get("class")
        return (draw_box(image, box), scores, text, trace, gr.update(visible=asking, value=None),
                key, gr.update(visible=key is not None), "")

    def choose(choice, trace):
        if not trace or not choice:
            return "", None, hidden
        answers = trace["stage4_advice"]["answers"]
        key = answers.get(choice, "refer")
        if key == "refer":
            return advice_markdown(doctor, doctor.advice_for("refer", [])), None, hidden
        card = doctor.advice["care"][key]
        return care_markdown({**card, "name": card["name"]}), key, gr.update(visible=True)

    def ask(question, key):
        if not key or not question.strip():
            return ""
        return answer_markdown(doctor.answer(question.strip(), key))

    with gr.Blocks(title="Leaf Doctor") as app:
        gr.Markdown("## Leaf Doctor\nA tomato leaf triage assistant. Upload a photo of one leaf.")
        trace_state = gr.State()
        with gr.Row():
            with gr.Column():
                photo = gr.Image(type="pil", label="Photo")
                go = gr.Button("Check this leaf", variant="primary")
                if examples:
                    gr.Examples(examples, inputs=photo)
            with gr.Column():
                found = gr.Image(label="Stage 1: leaf the finder picked", interactive=False)
                scores = gr.Label(label="Stage 2 and 3: calibrated probabilities", num_top_classes=3)
        advice = gr.Markdown()
        choice = gr.Radio(["A", "B", "not sure"], label="Your answer", visible=False)
        follow_up = gr.Markdown()
        class_state = gr.State()
        with gr.Group(visible=False) as asking_box:
            own_question = gr.Textbox(label="Ask about your plant", placeholder="Can I still eat the tomatoes?")
            ask_button = gr.Button("Ask")
            own_answer = gr.Markdown()
        with gr.Accordion("Full trace", open=False):
            trace_view = gr.JSON()

        go.click(run, inputs=photo, outputs=[found, scores, advice, trace_state, choice,
                                             class_state, asking_box, own_answer])
        trace_state.change(lambda t: t, inputs=trace_state, outputs=trace_view)
        choice.change(choose, inputs=[choice, trace_state], outputs=[follow_up, class_state, asking_box])
        ask_button.click(ask, inputs=[own_question, class_state], outputs=own_answer)
        own_question.submit(ask, inputs=[own_question, class_state], outputs=own_answer)
    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--run", default="change_ensemble")
    parser.add_argument("--examples", type=Path)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    examples = sorted(str(p) for p in args.examples.glob("*.jpg")) if args.examples else []
    doctor = LeafDoctor(args.runs, args.run)
    build(doctor, examples).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
