"""
evaluate.py
-----------
Two-part evaluation, as required by the task spec:

1. ML metrics: already computed by train_model.py -> models/eval_report.json
   (accuracy / precision / recall / F1 / ROC-AUC / confusion matrix).

2. LLM output quality: since there's no ground-truth "intent score" to
   compute accuracy against, we do a structured manual quality review --
   run the LLM assessor over a stratified sample of leads and print a
   table for a human to eyeball (does "hot" actually look hot?). This
   also doubles as an integration smoke test for the LLM call + fallback
   path.

Run:
    python evaluate.py
"""

import json
import pandas as pd

from preprocessing import load_and_clean
from llm_assessment import assess_lead
from hybrid_scorer import score_lead


def print_ml_report():
    with open("models/eval_report.json") as f:
        m = json.load(f)
    print("=== ML Baseline (scikit-learn RandomForest) ===")
    for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        print(f"  {k:>10}: {m[k]}")
    print("  confusion_matrix [ [TN, FP], [FN, TP] ]:", m["confusion_matrix"])
    print("  top features:", list(m["feature_importances"].items())[:5])


def manual_llm_quality_review(n=8):
    df = load_and_clean("data/leads.csv")
    sample = df.sample(n=n, random_state=1)
    print(f"\n=== Manual LLM Quality Review (n={n}) ===")
    rows = []
    for _, r in sample.iterrows():
        res = assess_lead(r["inquiry_message"], r["job_title"], r["industry"])
        rows.append({
            "message": (r["inquiry_message"][:45] + "...") if len(r["inquiry_message"]) > 45 else r["inquiry_message"],
            "llm_score": res["intent_score"],
            "llm_tag": res["tag"],
            "source": res["source"],
            "actual_qualified": r["qualified"],
        })
    review_df = pd.DataFrame(rows)
    print(review_df.to_string(index=False))
    print("\nNote: 'source'==fallback means no live LLM call was made in this "
          "environment (no API key / no network) -- wire up OPENROUTER_API_KEY "
          "to see real LLM reasoning here.")


def hybrid_smoke_test():
    print("\n=== Hybrid End-to-End Smoke Test (3 sample leads) ===")
    df = load_and_clean("data/leads.csv")
    for _, r in df.sample(n=3, random_state=2).iterrows():
        lead = r.to_dict()
        result = score_lead(lead)
        print(f"lead_id={lead.get('lead_id')} -> score={result['final_score']} "
              f"decision={result['decision']} degraded={result['degraded']}")


if __name__ == "__main__":
    print_ml_report()
    manual_llm_quality_review()
    hybrid_smoke_test()
