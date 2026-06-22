# TakeMeter — Planning Document
**Community:** r/nba (NBA subreddit)

---

## 1. Community Choice

I chose **r/nba** because it is one of the largest sports communities on Reddit (~8 million members), with a constant, high-volume stream of text-heavy posts that vary dramatically in quality. The community explicitly values discourse quality — regular members distinguish between "actual analysis" and "hot takes," and the subreddit's culture rewards substantive argument while poking fun at empty hype. This makes it a natural fit for a classification task: the distinctions I'm measuring are ones the community already cares about and argues over constantly.

The variety of discourse is ideal: game-thread reactions (pure emotion), stat-backed arguments (structured analysis), and bold opinion posts (hot takes) all appear in large numbers, making it feasible to collect balanced data across all three labels.

---

## 2. Label Taxonomy

### Label 1: `analysis`
**Definition:** The post makes a structured argument backed by statistics, historical comparison, or tactical observation. Evidence is specific and verifiable; the post reasons toward a conclusion rather than merely asserting it.

**Example 1:**
> "LeBron's usage rate this postseason (34.2%) is the highest it's been since 2018, which explains why his efficiency is down in clutch moments. Teams are keying on him more deliberately than any point since the Celtics series — help rotations are coming 1.5 seconds earlier than his regular-season average."

**Example 2:**
> "People forget the Warriors' net rating in the half-court was actually below league average last year (+0.8). All their offensive success came from transition and off turnovers. That's not sustainable against a playoff defense that limits live-ball turnovers."

---

### Label 2: `hot_take`
**Definition:** A bold, confident opinion stated without supporting evidence, or with evidence that is cherry-picked or decorative rather than genuinely reasoned. The claim might be true, but the post asserts rather than argues.

**Example 1:**
> "Kyrie Irving is the most skilled ball-handler to ever play the game. Not even close. Nobody touches him."

**Example 2:**
> "The Celtics are frauds and always will be. They've had every advantage this decade and still can't close. Same story every year."

---

### Label 3: `reaction`
**Definition:** An immediate emotional response to a specific event (a game, a trade, a play). Little to no argument — the post expresses a feeling in the moment. Reactions can be positive, negative, or incredulous, but they don't attempt to reason or evaluate beyond the immediate moment.

**Example 1:**
> "THAT CURRY THREE AT THE BUZZER I AM GOING INSANE"

**Example 2:**
> "They really just traded him for two second-round picks. I can't believe what I'm watching."

---

## 3. Hard Edge Cases

### Anticipated Hard Case: Stat-backed hot take
**Post:** "LeBron is overrated — his playoff win rate against top-seeded opponents is below .500."

**Problem:** This could be `hot_take` (bold claim, accusatory framing) or `analysis` (cites a specific stat).

**Decision rule:** If a post provides specific, verifiable evidence that *genuinely supports* the claim as part of a reasoning chain, label it `analysis`. If the evidence is selected for rhetorical effect (one cherry-picked stat, no context, no counter-consideration), label it `hot_take`. The test: would removing the statistic make the post collapse into pure assertion? If yes → `hot_take`. The one-stat post above is borderline; the framing is accusatory and the single stat is chosen to wound rather than reason. → `hot_take`.

### Anticipated Hard Case: Emotional reaction with embedded opinion
**Post:** "That loss hurt. But honestly this team just doesn't have the mental toughness to win in May. It's been the same story three years in a row."

**Problem:** Starts as a `reaction` but then makes a recurring-pattern claim. 

**Decision rule:** If the post *primarily* expresses an emotional response and any opinion is incidental or tacked on, label it `reaction`. If the opinion takes more than half the post and makes a claim beyond the immediate event, label it `hot_take`. The post above is primarily reaction with a hot take tacked on — the anchor is the game result. → `reaction`.

### Anticipated Hard Case: Short analytical-sounding post
**Post:** "Jokic simply doesn't have the athleticism for the modern game."

**Problem:** Sounds like an analysis claim but offers no evidence.

**Decision rule:** Analytical vocabulary alone does not make a post `analysis`. A claim must include specific, verifiable support. Without it, any confident opinion is `hot_take`.

---

## 4. Data Collection Plan

**Source:** r/nba public posts and comments via Reddit (manual collection from browser). Specifically: top posts of the past month, game threads, and discussion threads in the "Discussion" flair.

**Target distribution:**
- `analysis`: ~75 examples (37.5%)
- `hot_take`: ~75 examples (37.5%)
- `reaction`: ~60 examples (30%)

**Collection strategy:** Read each post before labeling. Collect from multiple threads and time periods to avoid topic bias (don't pull all examples from one game or player discussion).

**If a label is underrepresented:** After 150 examples, check distribution. If any label is under 20%, specifically seek out threads where that label is likely to appear (game threads for `reaction`, discussion threads for `analysis`, post-game hot takes for `hot_take`).

**What to exclude:** Posts that are entirely questions with no opinion ("Who do you think will win the West?"), memes with no text, or posts too short to classify (under 10 words).

---

## 5. Evaluation Metrics

**Why accuracy alone is insufficient:** If the model learns to always predict `hot_take` (the most common kind of post), it might achieve 40% accuracy while completely missing `analysis` and `reaction`. That would be a useless classifier.

**Chosen metrics:**
- **Per-class F1 score** (primary metric): F1 balances precision and recall for each label. Since no label should be sacrificed for overall accuracy, I need all three F1 scores to be meaningful.
- **Macro-averaged F1**: Treats each class equally — penalizes the model if it ignores any class.
- **Confusion matrix**: Tells me *which* label pairs are confused and in which direction, enabling specific diagnosis.
- **Overall accuracy**: Reported for completeness and comparison against baseline.

**Why not just precision or just recall?** The costs of false positives and false negatives are roughly symmetric here — I don't have a domain reason to weight one error type over another. F1 is the right summary.

---

## 6. Definition of Success

**Minimum acceptable:** Fine-tuned model achieves macro F1 ≥ 0.65 on the test set and outperforms the zero-shot Groq baseline by at least 10 percentage points on macro F1. Every class must have F1 ≥ 0.50 — a model that ignores any label entirely is not useful.

**Good enough for deployment:** Macro F1 ≥ 0.75, no class F1 below 0.65. At that threshold, the classifier would be genuinely useful for surfacing high-quality discussion in a community tool.

**Red flags:** If accuracy exceeds 95%, check for test leakage. If fine-tuned performance is below baseline, investigate class imbalance or labeling inconsistency before reporting.

---

## 7. AI Tool Plan

### Label stress-testing
Before finalizing labels, I will give Claude my three label definitions and the two edge case descriptions, and ask it to generate 10 posts that sit at the boundary between `analysis` and `hot_take`. If it produces posts I cannot classify cleanly, I will tighten definitions before annotating 200 examples. *(Completed before starting Milestone 3.)*

### Annotation assistance
I will use Groq (llama-3.3-70b-versatile) to pre-label batches of ~50 examples at a time, using my label definitions as the prompt. I will then review every pre-assigned label and correct errors. I will track which examples were pre-labeled with a `prelabeled` column in the CSV (removed before training). I will disclose this in the AI usage section of the README.

### Failure analysis
After fine-tuning, I will paste my list of wrong predictions into Claude and ask it to identify patterns — common themes, label pairs, post length, presence of sarcasm, etc. I will then verify those patterns by re-reading the examples myself and report what I confirmed vs. what I discarded.

---

## 8. Hard Annotation Decisions (updated during Milestone 3)

During annotation, the following examples caused genuine difficulty:

**Difficult example 1:**
> "Giannis is a one-trick pony without a jump shot. Yes, he scored 40 but two of those quarters he was invisible."

→ *Decision:* `hot_take`. The stat (40 points) is used rhetorically to dismiss his performance, not to reason about it. The claim ("one-trick pony") is the assertion; the evidence is selected to undermine rather than support.

**Difficult example 2:**
> "I can't believe they benched him in the fourth. His +/- in fourth quarters this season is +8.3, which is third in the league. That's a coaching blunder."

→ *Decision:* `analysis`. The stat is specific and directly supports the claim. The reasoning chain is clear: bench him → lose his positive impact → bad decision.

**Difficult example 3:**
> "That game was embarrassing. This team has no identity. The ownership needs to do something."

→ *Decision:* `reaction`. The post is anchored to a specific game result and expresses escalating frustration. The "ownership" claim is a hot-take tacked on, but the primary register is emotional reaction. Per the decision rule in Section 3, → `reaction`.

---

## 9. Stretch Features Plan

Updated before starting stretch work:

- [ ] **Inter-annotator reliability**: Prepare a 30-example sample for another person to label independently, then compute simple agreement and Cohen's kappa. I created `inter_annotator_sample.csv`; this remains incomplete until a real second annotator fills `second_annotator_label`.
- [ ] **Confidence calibration**: Add a notebook section that bins fine-tuned predictions by confidence and reports whether higher-confidence bins are more accurate. Section 4A now exports `confidence_calibration.csv` and `test_predictions.csv`; the report should be filled after re-running the notebook.
- [x] **Error pattern analysis**: Identify systematic patterns beyond individual wrong predictions. I confirmed two recurring patterns: short casual hot takes drifting into `reaction`, and aggressive stat-framed posts drifting into `hot_take`.
- [x] **Deployed interface**: Build a Gradio app that accepts a post and returns label + confidence. Section 7 of the main notebook uses the fine-tuned model directly, and `app.py` can run the saved fine-tuned model locally.
