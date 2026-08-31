# AI Lead Scoring & Qualification Model

**Category:** AI/ML &nbsp;|&nbsp; **Difficulty:** Advanced &nbsp;|&nbsp; **Primary tech:** scikit-learn + LLM

## Objective

Score inbound leads (form submissions) using a **hybrid** approach: a trained
scikit-learn classifier reads the structured fields (company size, budget,
title, urgency, engagement), while an LLM reads the free-text inquiry message
to assess qualitative buying intent. The two scores are blended into one
final 0–100 score and a Qualified / Needs Review / Not Qualified decision.

## Problem statement

Sales teams get inbound leads from many channels but can't manually triage
all of them fast enough. Structured firmographic data (company size, budget,
title) predicts fit, but it misses *intent*, which usually only shows up in
what the lead actually wrote. A pure ML model on structured fields ignores
that text; a pure LLM-on-everything approach is slow, expensive at scale,
and weak on numeric feature interactions. This project combines both.

## Architecture

```
inbound lead (form fields + free text)
        │
        ├──► preprocessing.py ──► structured features ──► scikit-learn
        │                                                  RandomForest
        │                                                  → P(qualified)
        │
        └──► inquiry_message ──► llm_assessment.py (OpenRouter API)
                                  → intent_score 0–100, tag, reasoning
        │
        ▼
   hybrid_scorer.py
   final_score = 0.6·ML + 0.4·LLM   (normal)
   final_score = 0.85·ML + 0.15·LLM (degraded — LLM fallback or ML error)
        │
        ▼
   decision: Qualified (≥70) / Needs Review (45–69) / Not Qualified (<45)
```

## Project layout

```
lead-scoring/
├── data/leads.csv          # 1000-row synthetic dataset (generate_data.py)
├── models/
│   ├── lead_model.joblib   # trained RandomForest (train_model.py)
│   └── eval_report.json    # ML metrics
├── generate_data.py        # dataset generator + rationale
├── preprocessing.py        # cleaning / feature engineering
├── train_model.py          # ML baseline training + evaluation
├── llm_assessment.py       # LLM qualitative scoring + fallback handling
├── hybrid_scorer.py        # combines ML + LLM into final score
├── evaluate.py             # ML metrics + manual LLM quality review
├── cli.py                  # CLI interface (interactive + batch)
├── app.py                  # Streamlit interface
├── requirements.txt
├── .env.example
└── .gitignore
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env            # then add your OPENROUTER_API_KEY
python generate_data.py         # build the dataset
python train_model.py           # train the ML baseline
python evaluate.py              # see ML metrics + LLM quality sample
```

Run it:

```bash
python cli.py                                   # interactive single-lead
python cli.py --batch data/leads.csv --out scored.csv   # batch scoring
streamlit run app.py                            # web UI
```

The app and CLI work fully **without** an API key — the LLM side just runs
in labeled "fallback" mode (see Edge cases below) instead of crashing.

## Dataset

`data/leads.csv` is synthetically generated (`generate_data.py`) because
real CRM exports are proprietary. Labels come from a weighted, noisy
combination of company size, budget, title seniority, urgency, engagement,
and message intent — not a hand-coded rule the model can trivially learn,
which is why ML accuracy isn't near-perfect (see below). A handful of rows
are deliberately corrupted (empty message, missing company size, an extreme
outlier) to exercise the edge-case handling described further down.

## Evaluation

**ML baseline** (RandomForestClassifier, 300 trees, 80/20 split, from `models/eval_report.json`):

| Metric | Value |
|---|---|
| Accuracy | 0.65 |
| Precision | 0.615 |
| Recall | 0.615 |
| F1 | 0.615 |
| ROC-AUC | 0.719 |

Top predictive features: `company_size_clean`, `engagement_score`,
`time_on_site_min`, `message_len`, `title_rank`.

**LLM output:** there's no ground-truth "intent score" to compute accuracy
against, so `evaluate.py` runs a structured manual quality review — a
stratified sample of leads scored by the LLM, printed alongside the actual
label, for a human to sanity-check that "hot" messages really do read as
hot. This doubles as an integration smoke test for the API call + fallback
path.

## Edge case handling

| Case | Handling |
|---|---|
| Empty / whitespace-only inquiry message | Skipped before the LLM call; deterministic low-intent fallback (`intent_score=20, tag=cold`) — avoids wasting an API call on nothing |
| Missing `OPENROUTER_API_KEY` | `llm_assessment.py` returns a neutral fallback (`score=50, confidence=low`) instead of raising |
| LLM API timeout / network / rate-limit error | Caught explicitly, returns labeled fallback with the error reason attached |
| LLM returns malformed JSON | Caught, falls back, doesn't crash the pipeline |
| Missing `company_size` (NaN) | Median-imputed, flagged via `company_size_missing` |
| Extreme outlier value (e.g. company_size in the millions) | Clipped at the 99th percentile |
| Fully empty lead submitted | `hybrid_scorer.py` short-circuits to score 0 / Not Qualified rather than running a meaningless model call |
| Low-confidence LLM result | Hybrid weighting automatically shifts from 60/40 to 85/15 (ML/LLM) and the result is flagged `degraded=True` |

## Security

- `OPENROUTER_API_KEY` is read from `.env` via `python-dotenv`; `.env` is
  git-ignored (`.env.example` is the committed template).
- The key is only ever used server-side in `llm_assessment.py` — it's never
  sent to or read by the Streamlit frontend / browser.

## Limitations & what would improve it next

- **Synthetic data**: trained on generated leads, not real CRM history —
  the model needs to be retrained on real outcomes before production use.
- **Modest ML accuracy (65%, ROC-AUC 0.72)**: intentional — the labels
  include noise to mimic real-world ambiguity, but it also means this
  baseline has real room to improve (more features, gradient boosting,
  hyperparameter search).
- **No ground truth for LLM scoring**: intent scores are only checked by
  manual review, not benchmarked accuracy, since no labeled intent dataset
  exists.
- **Static prompt**: the LLM prompt isn't fine-tuned per industry; a
  healthcare lead and an e-commerce lead are scored with the same rubric.
- **Next steps**: swap in real historical data, add SHAP explanations for
  the ML side, cache LLM calls by message hash to cut cost, and A/B test
  the 60/40 blend weighting against actual conversion outcomes.
