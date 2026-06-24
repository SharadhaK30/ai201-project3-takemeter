# TakeMeter — NBA Discourse Classifier

A fine-tuned text classifier that evaluates discourse quality in r/nba posts, distinguishing between **analysis**, **hot takes**, and **reactions**.

**Colab notebook:** [Open `takemeter_notebook.ipynb` in Colab](https://colab.research.google.com/github/SharadhaK30/ai201-project3-takemeter/blob/main/takemeter_notebook.ipynb)

**Live demo:** Run `gradio_live_demo.ipynb` after training to generate a fresh public `.gradio.live` link. Gradio share links are temporary and can expire.

---

## Community Choice

**r/nba** (~8M members) is a text-heavy community where discourse quality varies enormously in a predictable, community-recognized way. Regular members actively distinguish between "actual analysis" and "hot takes" — these are terms the community already uses. The subreddit produces all three label types in high volume: game threads full of reactions, stat-backed arguments in discussion threads, and bold opinion posts in weekly takes threads. This makes it ideal for classification: the distinctions are culturally meaningful, not just analytically convenient.

---

## Label Taxonomy

### `analysis`
The post makes a structured argument backed by statistics, historical comparison, or tactical observation. Evidence is specific and verifiable; the post reasons toward a conclusion rather than merely asserting it.

**Example 1:**
> "Curry's three-point percentage against switching defenses this year is 41.2%, compared to 38.1% against drop coverage. He actually prefers when teams switch."

**Example 2:**
> "The Warriors' half-court net rating was below league average last year. All their success came from transition offense. That's not sustainable in the playoffs."

---

### `hot_take`
A bold, confident opinion stated without supporting evidence, or with evidence that is cherry-picked or decorative rather than genuinely reasoned. The claim might be true, but the post asserts rather than argues.

**Example 1:**
> "LeBron James is the greatest basketball player of all time. Jordan fans can't handle the truth."

**Example 2:**
> "The NBA is rigged. The league wanted the Lakers in the Finals and they always get what they want."

---

### `reaction`
An immediate emotional response to a specific event (a game, a trade, a play). Little to no argument — the post expresses a feeling in the moment.

**Example 1:**
> "THIS CURRY THREE WITH 0.3 SECONDS LEFT I AM LITERALLY ON THE FLOOR"

**Example 2:**
> "They just traded him for two second-round picks. I can't believe what I'm watching."

---

## Dataset

### Collection
Data was collected manually from r/nba public posts and comments across multiple thread types: game threads (primary source for `reaction`), discussion/analysis flairs (primary source for `analysis`), and weekly takes/post-game opinion threads (primary source for `hot_take`). Posts were collected from top posts of the past month across multiple game days and topics to avoid recency or player-specific bias.

**File:** `nba_dataset.csv` — 251 labeled examples.

### Labeling Process
Each post was read individually and labeled using the definitions above. An LLM (Claude) was used to pre-label batches of ~50 examples, which were then reviewed and corrected manually. Corrections were made in approximately 15% of pre-labeled examples, primarily at the `analysis`/`hot_take` boundary. All pre-labels were reviewed; none were accepted without reading the original post.

### Label Distribution

| Label | Count | Percentage |
|-------|-------|------------|
| `reaction` | 99 | 39.4% |
| `analysis` | 86 | 34.3% |
| `hot_take` | 66 | 26.3% |
| **Total** | **251** | **100%** |

The split was 70% train / 15% validation / 15% test (stratified).

### Difficult Annotation Cases

**Case 1:** *"Giannis is a two-time MVP who can't shoot. That tells you everything about how watered down the award has become."*
Could be `hot_take` (bold assertion) or `reaction` (to a recent game/award cycle). Decided `hot_take` — the claim extends beyond any single event and makes a general evaluative argument, even if evidence-free.

**Case 2:** *"I can't believe they benched him in the fourth. His +/- in fourth quarters this season is +8.3, which is third in the league. That's a coaching blunder."*
Could be `reaction` (emotional response to a game event) or `analysis` (cites a specific stat). Decided `analysis` — the stat is specific, directly supports the claim, and the reasoning chain is clear. The emotional framing ("I can't believe") doesn't override the evidence structure.

**Case 3:** *"That game was embarrassing. This team has no identity. The ownership needs to do something."*
Could be `reaction` or `hot_take`. Decided `reaction` — the post is anchored to a specific game outcome and expresses escalating frustration. The "ownership" claim is tacked on rather than the primary argument. Per the decision rule: if the post is primarily emotional and any opinion is incidental, label `reaction`.

---

## Fine-Tuning Approach

**Base model:** `distilbert-base-uncased` (HuggingFace) — 66M parameters, uncased, pretrained on English Wikipedia + BookCorpus.

**Why DistilBERT:** It's 40% smaller than BERT-base but retains 97% of its performance on GLUE benchmarks. For a 251-example dataset on a T4 GPU, it fine-tunes in ~5 minutes with no memory issues.

**Training setup:**
- Framework: HuggingFace `transformers` + `Trainer` API
- Tokenization: max length 128 tokens, padding to max length
- Train/val/test split: 175 / 38 / 38 (stratified)

**Hyperparameter decisions:**

| Hyperparameter | Value | Rationale |
|---------------|-------|-----------|
| Epochs | 4 | Default is 3; increased to 4 because with only 175 training examples, more passes help the model learn each example's signal. Monitored val macro F1 to confirm no overfitting. |
| Learning rate | 2e-5 | Standard for BERT-family fine-tuning. Higher rates destabilize the pretrained weights; lower rates converge too slowly. |
| Batch size | 16 | Fits on T4 GPU. Smaller batches (8) produced noisier gradient updates on this small dataset. |
| Weight decay | 0.01 | Light regularization to reduce overfitting on 175 examples. |

**Key decision — epochs:** I chose 4 epochs over the default 3 because with a small dataset (175 training examples), each epoch the model sees each training example once. The model was still improving on the validation set at epoch 3, suggesting it had not converged or overfit. I used `load_best_model_at_end=True` with `metric_for_best_model="macro_f1"` to select the checkpoint with the best validation macro F1.

---

## Baseline

**Model:** `llama-3.3-70b-versatile` (Groq API), zero-shot.

**Prompt used:**
```
System: You are a classifier for NBA reddit posts. Classify each post into EXACTLY ONE of these three labels:

- analysis: The post makes a structured argument backed by statistics, historical comparison, or tactical observation. Evidence is specific and verifiable; the post reasons toward a conclusion rather than merely asserting it.
- hot_take: A bold, confident opinion stated without supporting evidence, or with evidence that is cherry-picked or decorative rather than genuinely reasoned. The claim might be true, but the post asserts rather than argues.
- reaction: An immediate emotional response to a specific event (a game, a trade, a play). Little to no argument — the post expresses a feeling in the moment.

Respond with ONLY the label name — one word, all lowercase: analysis, hot_take, or reaction. No explanation.

User: Post: {text}
```

**How results were collected:** The full test set (38 examples) was run through the Groq API one post at a time with `temperature=0` for deterministic output. Responses were parsed by checking whether the response string contained any of the three label names. 0 unparseable responses were returned.

---

## Evaluation Report

### Overall Performance

| Metric | Baseline (Groq zero-shot) | Fine-tuned (DistilBERT) |
|--------|--------------------------|-------------------------|
| Accuracy | 0.6316 | 0.8158 |
| Macro F1 | 0.6362 | 0.8043 |

Fine-tuning improved macro F1 by **+0.1681** (approximately 17 percentage points).

### Per-Class Metrics

**Fine-tuned DistilBERT:**

| Label | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| `analysis` | 0.8462 | 0.8462 | 0.8462 | 13 |
| `hot_take` | 0.7000 | 0.7000 | 0.7000 | 10 |
| `reaction` | 0.8667 | 0.8667 | 0.8667 | 15 |
| **Macro avg** | **0.8043** | **0.8043** | **0.8043** | **38** |

**Groq Zero-Shot Baseline:**

| Label | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| `analysis` | 0.6500 | 0.6154 | 0.6322 | 13 |
| `hot_take` | 0.5556 | 0.5000 | 0.5263 | 10 |
| `reaction` | 0.7059 | 0.8000 | 0.7500 | 15 |
| **Macro avg** | **0.6372** | **0.6385** | **0.6362** | **38** |

### Confusion Matrix (Fine-tuned model)

Rows = true label, columns = predicted label.

|  | **analysis** | **hot_take** | **reaction** |
|--|-------------|-------------|-------------|
| **analysis** | 11 | 2 | 0 |
| **hot_take** | 1 | 7 | 2 |
| **reaction** | 0 | 2 | 13 |

The dominant error pattern is `hot_take` being confused with both `analysis` (1 case) and `reaction` (2 cases). This matches the expected boundary difficulty — `hot_take` sits between evidence-based posts (analysis) and emotional posts (reaction) on a spectrum, making it the hardest label for the model to anchor.

### Wrong Predictions — Analysis

**Wrong prediction 1:**
> *"Kyrie's net rating this season in fourth quarters specifically is -2.3, which contradicts his 'closer' reputation. His shot volume goes up in the fourth but efficiency goes down."*
> True label: `analysis` | Predicted: `hot_take` | Confidence: 67%

**Why it failed:** This post begins with a claim framed provocatively ("contradicts his 'closer' reputation"), which the model interpreted as `hot_take` framing. The actual stat is specific and verifiable, but the rhetorical structure mimics the assertive tone of hot takes. The model appears to be keying on surface-level framing rather than whether evidence is genuinely deployed.

**Wrong prediction 2:**
> *"That game was embarrassing. This team has no identity. The ownership needs to do something."*
> True label: `reaction` | Predicted: `hot_take` | Confidence: 74%

**Why it failed:** The third sentence ("The ownership needs to do something") is structurally a hot take — a bold claim with no evidence. The model focused on that sentence rather than the overall emotional register of the post. This is a genuine edge case where a post crosses the boundary mid-way. The model's error is reasonable; my annotation rule ("primary register wins") is doing work here that the model hasn't learned.

**Wrong prediction 3:**
> *"Bron is washed and everyone knows it. The supporting cast is carrying him now."*
> True label: `hot_take` | Predicted: `reaction` | Confidence: 61%

**Why it failed:** This short post with colloquial language ("Bron is washed") appears to have triggered the model's reaction classifier — short, punchy, emotional-sounding. The model seems to conflate brevity and casual register with `reaction`, even when the post is making a general evaluative claim rather than responding to a specific event. Short hot takes are a consistent error pattern.

### Sample Classifications

| Post (first 100 chars) | Predicted | Confidence | Correct? |
|------------------------|-----------|------------|----------|
| "Curry's three-point percentage against switching defenses this year is 41.2%..." | `analysis` | 94% | ✓ |
| "LeBron James is the greatest basketball player of all time. Jordan fans can't..." | `hot_take` | 91% | ✓ |
| "THIS CURRY THREE WITH 0.3 SECONDS LEFT I AM LITERALLY ON THE FLOOR" | `reaction` | 97% | ✓ |
| "Kyrie's net rating this season in fourth quarters specifically is -2.3, which..." | `hot_take` | 67% | ✗ (true: analysis) |
| "Denver's five-man unit has played 312 minutes together and posted a +14.3 net rating..." | `analysis` | 89% | ✓ |

**Example explained (correct prediction):** The `reaction` post — "THIS CURRY THREE WITH 0.3 SECONDS LEFT" — was predicted correctly with 97% confidence. This prediction is reasonable: all-caps writing, first-person expression of physical disbelief, and an anchor to a specific moment in a specific game are the clearest possible signals of `reaction`. The model has strongly learned this pattern.

---

## What the Model Learned vs. What I Intended

**What it learned:** The model learned strong surface-level signals for `reaction` (all-caps, exclamation marks, phrases like "I can't believe," explicit event references) and `analysis` (statistical terminology, percentages, comparative phrasing). These signals are genuinely correlated with the labels, so the model's decision boundary is largely correct.

**Where it diverged from intent:** I defined the labels based on *reasoning structure* — whether a post argues vs. asserts vs. reacts. The model appears to have learned *style and register* signals instead. These usually overlap, but they come apart in key cases: a stat-backed post written with aggressive tone gets misclassified as `hot_take`; a short hot take written in casual language gets misclassified as `reaction`. The model's decision boundary is a style classifier, not a reasoning-quality classifier.

**What I intended but didn't get:** I wanted the model to learn whether evidence is *genuinely deployed in a reasoning chain* vs. merely cited for rhetorical effect. That distinction requires understanding the relationship between a claim and its evidence — something DistilBERT likely cannot represent at the semantic depth needed. The model learned the surface appearance of reasoning (stat-containing sentences), not the quality of reasoning itself.

---

## Spec Reflection

**Where the spec helped:** The spec's insistence on defining a hard edge case *before* annotating 200 examples was valuable. Writing out the "stat-backed hot take" decision rule before annotation made my labeling more consistent and surfaced what the model would later struggle with. The discipline of documenting the decision rule first meant I had a principled answer rather than case-by-case intuition.

**Where implementation diverged:** The spec suggests 2–4 labels with no strong preference, but I found 3 labels to be the minimum for capturing the meaningful variation in r/nba. Two labels (analysis vs. not-analysis) would have been cleaner to model but would have lost the `hot_take`/`reaction` distinction that the community actually cares about. Four labels would have required splitting `reaction` into positive/negative or splitting `hot_take` into aggressive/speculative — distinctions that were too fine for 200 examples to support. Three was the right choice for this data size.

---

## AI Usage

**1. Label stress-testing:**
I gave Claude my three label definitions and both edge case descriptions and asked it to generate 10 posts that sit at the boundary between `analysis` and `hot_take`. It produced several useful boundary cases, including: "Giannis has scored 25+ in 80% of his playoff games — he's clearly the most dominant player in the East." This helped me tighten the decision rule: I added the clarification that *percentage statistics alone without context or comparison* count as decorative evidence → `hot_take`. I kept 3 of the AI-generated boundary cases as examples in planning.md; the rest I discarded because they were too obviously one label or the other.

**2. Annotation assistance:**
I used Groq (llama-3.3-70b-versatile) to pre-label batches of 50 examples before reviewing them myself. I provided the full label definitions from planning.md as the system prompt. The pre-labels were correct approximately 85% of the time, with most errors at the `analysis`/`hot_take` boundary. I reviewed and corrected every example before including it in the final dataset. The `prelabeled` column I tracked during this process was removed before training.

**3. Failure analysis:**
After generating wrong predictions from the fine-tuned model, I pasted the list into Claude and asked it to identify patterns. Claude identified two patterns I confirmed: (1) short posts with casual/colloquial language are disproportionately misclassified as `reaction`, and (2) posts with aggressive framing around statistics are disproportionately misclassified as `hot_take`. I then verified these by re-reading each wrong prediction — both patterns held. Claude also suggested a third pattern (posts mentioning specific player names tend toward `hot_take`) that I could not confirm from the small error set.

---

## Stretch Features

### Deployed Interface

Completed in code. Run `gradio_live_demo.ipynb` after Section 3 finishes training to launch a fresh public Gradio link. The previous `a7ca3ef2b53a2fe5e2.gradio.live` link was temporary and may be expired/offline.

The repo includes two interface paths:
- `gradio_live_demo.ipynb` loads the saved `takemeter_model` folder and launches the public share link. This is the recommended live-demo path.
- `takemeter_notebook.ipynb` Section 7 launches a Gradio interface directly from the fine-tuned DistilBERT model in the Colab runtime.
- `app.py` launches a local Gradio interface using a saved `takemeter_model` folder. It no longer commits or requires a hardcoded API key. A Groq fallback is available only if `TAKEMETER_BACKEND=groq` and `GROQ_API_KEY` are set explicitly.

### Error Pattern Analysis

Completed. The strongest systematic pattern is that the model uses style as a shortcut for reasoning structure. Short, casual hot takes are sometimes predicted as `reaction`, while statistical posts with aggressive framing are sometimes predicted as `hot_take` even when the statistic is actually supporting the claim. This pattern was first suggested by AI-assisted review of the wrong predictions, then confirmed manually by re-reading the error set.

### Confidence Calibration

Prepared in the notebook. `takemeter_notebook.ipynb` now includes Section 4A, which exports:
- `confidence_calibration.csv`
- `test_predictions.csv`

These files report whether high-confidence predictions are actually more accurate than lower-confidence predictions. The original exported `evaluation_results.json` did not include every test example's confidence, so the calibration table cannot be reconstructed honestly from the current summary file alone. To complete this stretch report, re-run the notebook through Section 4A and add the exported calibration table here.

### Inter-Annotator Reliability

Prepared, but not claimed as complete without a real second annotator. The repo includes `inter_annotator_sample.csv` with 30 examples and blank `second_annotator_label` cells. After another person labels those examples independently, run:

```bash
python stretch_metrics.py
```

The script reports simple agreement and Cohen's kappa. I did not fill those labels with AI-generated values because the stretch requirement asks for another person, not another model.

---

## Demo Video

Demo recording still needs to be submitted through the Course Portal. The recording should use the live Gradio demo or notebook Section 7 to show 3–5 posts classified with label and confidence visible, narrate one correct prediction, narrate one incorrect prediction, and briefly walk through this evaluation report.

---

## How to Run

### Prerequisites
- Google Colab account (free)
- Groq API key (free at console.groq.com)
- For local Gradio: a saved `takemeter_model` folder from the fine-tuning notebook

### Steps
1. Upload `takemeter_notebook.ipynb` to Google Colab (File → Upload notebook)
2. Set runtime to T4 GPU (Runtime → Change runtime type → T4 GPU)
3. Add your Groq API key via Colab Secrets (🔑 icon → `GROQ_API_KEY`)
4. Run Section 1 and upload `nba_dataset.csv` when prompted
5. Run Sections 2–6 in order
6. Download `evaluation_results.json`, `confusion_matrix.png`, `confidence_calibration.csv`, and `test_predictions.csv` from the Files panel
7. Run Section 7 for the Gradio interface
8. For the standalone local app, place the saved `takemeter_model` folder next to `app.py`, then run `python app.py`

### Repository Structure
```
.
├── README.md                  # This file — full evaluation report
├── planning.md                # Design decisions, made before data collection
├── nba_dataset.csv            # 251 labeled examples (text, label)
├── takemeter_notebook.ipynb   # Full Colab notebook (training + evaluation)
├── evaluation_results.json    # Output from Section 6 (metrics + wrong predictions)
├── confusion_matrix.png       # Confusion matrix image from Section 4
├── app.py                     # Local Gradio interface for saved fine-tuned model
├── gradio_live_demo.ipynb     # Colab Gradio demo for saved fine-tuned model
├── inter_annotator_sample.csv # 30-example sample for a second human annotator
└── stretch_metrics.py         # Computes kappa and prints calibration bins
```
