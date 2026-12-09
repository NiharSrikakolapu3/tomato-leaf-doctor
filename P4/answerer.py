"""Answer a gardener's own question from the diagnosed disease's fact sheet, citing its sentences.
Sentences that fail the step-to-source check are replaced by a quote of the sentence they cite."""
import re

from labels import DISPLAY
from source_check import checked_steps

STUDENT = "Qwen/Qwen2.5-1.5B-Instruct"
REFUSAL = "NOT IN SHEET"
QA_SYSTEM = (
    "You answer a home gardener's question using only the numbered fact sheet sentences you "
    "are given. Never add advice, products, numbers or facts that are not in the sentences."
)
QA_RULES = (
    "Answer in 1 to 3 short sentences. Use only the numbered sentences above and reuse their "
    "words. Keep every 'do not', every number and every product name as written. Do not start "
    "with yes or no. End each sentence with the number of the sentence it comes from in "
    f"brackets, like [4]. If the numbered sentences do not answer the question, reply with "
    f"exactly: {REFUSAL}"
)
CITATION = re.compile(r"\[\s*([\d,\s]+)\]")
ANSWER_PIECE = re.compile(r"(.+?)\s*\[\s*([\d,\s]+)\]\s*[.!?]?\s*")
MAX_SENTENCES = 3


def class_context(passages, key):
    """(title, disease, sentences) for a class, or for merged classes joined with "+"."""
    members = key.split("+")
    title = " and ".join(passages[m]["title"] for m in members)
    disease = " or ".join(DISPLAY[m] for m in members)
    sentences = [s for m in members for s in passages[m]["symptoms"] + passages[m]["care"]]
    return title, disease, sentences


def qa_prompt(title, disease, sentences, question):
    numbered = "\n".join(f"[{i + 1}] {s}" for i, s in enumerate(sentences))
    return (
        f"Fact sheet: {title}\n{numbered}\n\n"
        f"The app found {disease} on the gardener's plant.\n"
        f"Gardener's question: {question}\n\n{QA_RULES}"
    )


def qa_messages(title, disease, sentences, question):
    return [{"role": "system", "content": QA_SYSTEM},
            {"role": "user", "content": qa_prompt(title, disease, sentences, question)}]


def is_refusal(text):
    return text.strip().upper().startswith(REFUSAL)


def parse_answer(text):
    """Split an answer into [(sentence, cited 0-based indices)], or None for a refusal. Uncited text
    becomes one sentence with no citations."""
    if is_refusal(text):
        return None
    pieces = []
    position = 0
    for match in ANSWER_PIECE.finditer(text):
        if match.start() != position and text[position:match.start()].strip():
            pieces.append((text[position:match.start()].strip(), []))
        cited = [int(n) - 1 for n in re.findall(r"\d+", match.group(2))]
        pieces.append((match.group(1).strip(), cited))
        position = match.end()
    rest = text[position:].strip()
    if rest:
        pieces.append((rest, []))
    return [(full_stop(sentence), cited) for sentence, cited in pieces if sentence][:MAX_SENTENCES]


def full_stop(sentence):
    """The citation pattern takes the period after "[4]", so it is put back."""
    return sentence if sentence.endswith((".", "!", "?", ":")) else sentence + "."


def checked_answer(text, sentences):
    """What the gardener is shown, with every check result. Returns {"refused", "parts",
    "supported", "written"}."""
    parsed = parse_answer(text)
    if parsed is None:
        return {"refused": True, "parts": [], "supported": 0, "written": 0}
    parts = checked_steps(parsed, sentences)
    supported = sum(1 for part in parts if not part["quoted"])
    return {"refused": False, "parts": parts, "supported": supported, "written": len(parsed)}


def cited_sentences(text):
    """Every sentence number the raw answer cites, 0-based."""
    return sorted({int(n) - 1 for group in CITATION.findall(text) for n in re.findall(r"\d+", group)})


class QAWriter:
    """Qwen2.5-1.5B-Instruct with the trained adapter, greedy decoding."""

    def __init__(self, adapter, device):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = torch.float32 if device == "cpu" else torch.float16
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(STUDENT)
        base = AutoModelForCausalLM.from_pretrained(STUDENT, dtype=dtype)
        self.model = PeftModel.from_pretrained(base, str(adapter)).to(device).eval()

    def generate(self, messages, max_new_tokens=256):
        import torch

        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
