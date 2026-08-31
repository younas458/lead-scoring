"""
hybrid_scorer.py
-----------------
Combines the scikit-learn ML probability with the LLM qualitative intent
score into a single 0-100 lead score + qualification decision.

Weighting: 60% ML probability, 40% LLM intent score by default. If the LLM
call fell back (low confidence / empty message / API failure), we
automatically re-weight to 85% ML / 15% LLM and attach a `degraded=True`
flag, so a broken API call doesn't silently corrupt the score -- it's
down-weighted and disclosed instead.
"""

import joblib
import pandas as pd

from preprocessing import clean_dataframe, FEATURE_COLUMNS
from llm_assessment import assess_lead

MODEL_PATH = "models/lead_model.joblib"

ML_WEIGHT_NORMAL = 0.6
LLM_WEIGHT_NORMAL = 0.4
ML_WEIGHT_DEGRADED = 0.85
LLM_WEIGHT_DEGRADED = 0.15

_model_cache = {}


def _get_model():
    if "model" not in _model_cache:
        _model_cache["model"] = joblib.load(MODEL_PATH)
    return _model_cache["model"]


def score_lead(lead: dict) -> dict:
    """
    lead: dict with keys matching the raw CSV schema, e.g.
        {
          "company_size": 200, "industry": "SaaS", "job_title": "VP",
          "budget_usd": 10000, "source": "Referral", "pages_visited": 5,
          "time_on_site_min": 6.2, "email_opens": 3, "urgency": "high",
          "inquiry_message": "We are ready to buy..."
        }
    Returns a dict with the final hybrid score, decision, and a full
    breakdown of both sub-scores for transparency in the UI.
    """
    # --- Edge case: fully empty input dict ---
    if not lead or all(v in (None, "", 0) for v in lead.values()):
        return {
            "final_score": 0,
            "decision": "Not Qualified",
            "ml_probability": None,
            "llm_intent_score": None,
            "degraded": True,
            "notes": "Empty lead submitted; no scoring performed.",
        }

    df_raw = pd.DataFrame([lead])
    df_clean = clean_dataframe(df_raw)

    # --- ML side ---
    try:
        model = _get_model()
        X = df_clean[FEATURE_COLUMNS]
        ml_proba = float(model.predict_proba(X)[0, 1])  # P(qualified)
        ml_ok = True
    except Exception as e:  # noqa: BLE001
        ml_proba = 0.5
        ml_ok = False
        ml_error = str(e)

    # --- LLM side ---
    llm_result = assess_lead(
        inquiry_message=lead.get("inquiry_message", ""),
        job_title=lead.get("job_title", ""),
        industry=lead.get("industry", ""),
    )
    llm_score_0_100 = llm_result["intent_score"]
    llm_degraded = llm_result["confidence"] == "low"

    degraded = llm_degraded or not ml_ok
    if degraded:
        w_ml, w_llm = ML_WEIGHT_DEGRADED, LLM_WEIGHT_DEGRADED
    else:
        w_ml, w_llm = ML_WEIGHT_NORMAL, LLM_WEIGHT_NORMAL

    final_score = round((ml_proba * 100 * w_ml) + (llm_score_0_100 * w_llm), 1)

    if final_score >= 70:
        decision = "Qualified"
    elif final_score >= 45:
        decision = "Needs Review"
    else:
        decision = "Not Qualified"

    result = {
        "final_score": final_score,
        "decision": decision,
        "ml_probability": round(ml_proba, 3) if ml_ok else None,
        "llm_intent_score": llm_score_0_100,
        "llm_tag": llm_result["tag"],
        "llm_reasoning": llm_result["reasoning"],
        "llm_source": llm_result["source"],
        "weights_used": {"ml": w_ml, "llm": w_llm},
        "degraded": degraded,
        "notes": "" if not degraded else "Reduced LLM weight due to low-confidence LLM result or ML error.",
    }
    if not ml_ok:
        result["notes"] += f" ML error: {ml_error}"
    return result


if __name__ == "__main__":
    sample_lead = {
        "company_size": 300, "industry": "SaaS", "job_title": "VP",
        "budget_usd": 20000, "source": "Referral", "pages_visited": 6,
        "time_on_site_min": 8.5, "email_opens": 4, "urgency": "high",
        "inquiry_message": "We are ready to buy, budget approved, need a demo this week.",
    }
    print(score_lead(sample_lead))

    empty_lead = {
        "company_size": 0, "industry": "", "job_title": "", "budget_usd": 0,
        "source": "", "pages_visited": 0, "time_on_site_min": 0, "email_opens": 0,
        "urgency": "", "inquiry_message": "",
    }
    print(score_lead(empty_lead))
