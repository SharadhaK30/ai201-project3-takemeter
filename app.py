"""
TakeMeter: r/nba discourse classifier.

Preferred mode:
  1. Run takemeter_notebook.ipynb through training.
  2. Download/copy the saved fine-tuned model folder to ./takemeter_model.
  3. Run: python app.py

Optional fallback:
  TAKEMETER_BACKEND=groq GROQ_API_KEY=... python app.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Tuple

import gradio as gr


LABELS = ["analysis", "hot_take", "reaction"]
LABEL_INFO = {
    "analysis": ("Analysis", "#1d4ed8", "Structured argument backed by specific evidence."),
    "hot_take": ("Hot Take", "#b45309", "Bold opinion asserted without enough support."),
    "reaction": ("Reaction", "#7e22ce", "Immediate emotional response to a specific event."),
}

MODEL_DIR = Path(os.environ.get("TAKEMETER_MODEL_DIR", "takemeter_model"))
BACKEND = os.environ.get("TAKEMETER_BACKEND", "distilbert").lower()

tokenizer = None
model = None
torch = None
softmax = None
model_device = None
groq_client = None
load_error = ""


def _load_distilbert() -> None:
    global tokenizer, model, torch, softmax, model_device, load_error

    try:
        import torch as torch_module
        import torch.nn.functional as torch_softmax
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if not MODEL_DIR.exists():
            raise FileNotFoundError(
                f"Fine-tuned model folder not found at {MODEL_DIR.resolve()}"
            )

        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
        model.eval()
        torch = torch_module
        softmax = torch_softmax.softmax
        model_device = next(model.parameters()).device
    except Exception as exc:  # Displayed in the UI with instructions.
        load_error = str(exc)


def _load_groq() -> None:
    global groq_client, load_error

    try:
        from groq import Groq

        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set.")
        groq_client = Groq(api_key=api_key)
    except Exception as exc:
        load_error = str(exc)


if BACKEND == "groq":
    _load_groq()
else:
    _load_distilbert()


SYSTEM_PROMPT = """You are a classifier for r/nba posts.
Classify each post into exactly one label:

- analysis: structured argument backed by statistics, historical comparison, or tactical observation.
- hot_take: bold opinion asserted without solid supporting evidence, or with decorative/cherry-picked evidence.
- reaction: immediate emotional response to a specific game, trade, play, or event.

Return only valid JSON:
{"label": "analysis|hot_take|reaction", "confidence": 0.0}
"""


def _classify_distilbert(text: str) -> Tuple[str, float, Dict[str, float]]:
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
        padding=True,
    )
    inputs = {key: value.to(model_device) for key, value in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = softmax(logits, dim=-1)[0].detach().cpu().tolist()
    pred_id = int(max(range(len(probs)), key=lambda idx: probs[idx]))
    return LABELS[pred_id], float(probs[pred_id]), {
        label: float(probs[i]) for i, label in enumerate(LABELS)
    }


def _classify_groq(text: str) -> Tuple[str, float, Dict[str, float]]:
    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Post: {text}"},
        ],
        max_tokens=40,
        temperature=0,
    )
    raw = response.choices[0].message.content.strip()
    start = raw.find("{")
    end = raw.rfind("}") + 1
    data = json.loads(raw[start:end])
    label = str(data["label"]).strip().lower()
    if label not in LABELS:
        raise ValueError(f"Unexpected label: {label}")
    confidence = max(0.0, min(1.0, float(data.get("confidence", 0.0))))
    scores = {name: 0.0 for name in LABELS}
    scores[label] = confidence
    return label, confidence, scores


def classify(text: str) -> str:
    text = text.strip()
    if not text:
        return "<p>Enter an r/nba post or comment to classify.</p>"

    if load_error:
        return (
            "<div style='border:1px solid #dc2626;padding:12px;border-radius:6px'>"
            "<b>Model is not ready.</b><br>"
            f"{load_error}<br><br>"
            "Run the Colab notebook through training, save/download the "
            "<code>takemeter_model</code> folder, and place it next to "
            "<code>app.py</code>. For the optional Groq fallback, run with "
            "<code>TAKEMETER_BACKEND=groq</code> and set <code>GROQ_API_KEY</code>."
            "</div>"
        )

    try:
        if BACKEND == "groq":
            label, confidence, scores = _classify_groq(text)
            backend_name = "Groq zero-shot fallback"
        else:
            label, confidence, scores = _classify_distilbert(text)
            backend_name = "fine-tuned DistilBERT"

        title, color, description = LABEL_INFO[label]
        bars = []
        for name in LABELS:
            _, bar_color, _ = LABEL_INFO[name]
            pct = scores.get(name, 0.0)
            bars.append(
                "<div style='margin:6px 0'>"
                f"<b>{name}</b>: {pct:.1%}"
                "<div style='height:8px;background:#e5e7eb;border-radius:999px'>"
                f"<div style='height:8px;width:{pct * 100:.1f}%;"
                f"background:{bar_color};border-radius:999px'></div>"
                "</div></div>"
            )

        return (
            f"<div style='font-size:1.7rem;font-weight:700;color:{color}'>{title}</div>"
            f"<div style='margin:6px 0;color:#374151'>{description}</div>"
            f"<div><b>Confidence:</b> {confidence:.1%}</div>"
            f"<div style='font-size:0.85rem;color:#6b7280;margin-top:4px'>Backend: {backend_name}</div>"
            "<hr>"
            + "".join(bars)
        )
    except Exception as exc:
        return f"<p><b>Error:</b> {exc}</p>"


EXAMPLES = [
    ["Curry's three-point percentage against switching defenses this year is 41.2%, compared to 38.1% against drop coverage. He actually prefers when teams switch."],
    ["LeBron James is the greatest basketball player of all time. Jordan fans can't handle the truth."],
    ["THAT CURRY THREE AT THE BUZZER I AM GOING INSANE RIGHT NOW"],
    ["That game was embarrassing. This team has no identity. The ownership needs to do something."],
]


with gr.Blocks(title="TakeMeter", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # TakeMeter: NBA Discourse Classifier
        Classifies r/nba posts as `analysis`, `hot_take`, or `reaction` and displays model confidence.
        """
    )
    with gr.Row():
        with gr.Column(scale=2):
            post = gr.Textbox(
                lines=6,
                label="NBA post or comment",
                placeholder="Paste an r/nba post or comment here...",
            )
            button = gr.Button("Classify", variant="primary")
        with gr.Column(scale=2):
            output = gr.HTML(label="Prediction")

    button.click(classify, inputs=post, outputs=output)
    post.submit(classify, inputs=post, outputs=output)
    gr.Examples(examples=EXAMPLES, inputs=post)


if __name__ == "__main__":
    share = os.environ.get("GRADIO_SHARE", "false").lower() == "true"
    demo.launch(share=share)
