"""
app.py
------
Streamlit interface for the AI Lead Scoring & Qualification Model.
Lets a non-technical user score a single lead via a form, or upload a
CSV of leads to score in bulk.

Run:
    streamlit run app.py

Note: requires OPENROUTER_API_KEY in .env for live LLM scoring; without
it, the app still runs fully (ML side works normally) and clearly labels
the LLM side as "fallback" mode in the UI, matching the edge-case
handling in llm_assessment.py / hybrid_scorer.py.
"""

import streamlit as st
import pandas as pd

from hybrid_scorer import score_lead

st.set_page_config(page_title="AI Lead Scoring & Qualification", page_icon="🎯", layout="centered")

st.title("🎯 AI Lead Scoring & Qualification Model")
st.caption("Hybrid scoring: scikit-learn classifier (60%) + LLM qualitative assessment (40%)")

tab_single, tab_batch, tab_about = st.tabs(["Score a Lead", "Batch Upload", "About / Limitations"])

# ---------------- Single lead tab ----------------
with tab_single:
    with st.form("lead_form"):
        col1, col2 = st.columns(2)
        with col1:
            company_size = st.number_input("Company size (employees)", min_value=0, value=50)
            industry = st.selectbox("Industry", ["SaaS", "E-commerce", "Healthcare", "Finance",
                                                  "Manufacturing", "Education", "Real Estate",
                                                  "Logistics", "Retail", "Other"])
            job_title = st.selectbox("Contact title", ["C-Level", "VP", "Director", "Manager",
                                                         "Team Lead", "Individual Contributor",
                                                         "Student", "Other"])
            budget_usd = st.number_input("Stated budget (USD, 0 if none)", min_value=0, value=0, step=500)
            urgency = st.selectbox("Urgency", ["low", "medium", "high"], index=1)
        with col2:
            source = st.selectbox("Lead source", ["Organic Search", "Paid Ads", "Referral",
                                                    "LinkedIn", "Webinar", "Cold Outreach",
                                                    "Content Download", "Event"])
            pages_visited = st.number_input("Pages visited", min_value=0, value=3)
            time_on_site_min = st.number_input("Time on site (minutes)", min_value=0.0, value=3.0)
            email_opens = st.number_input("Email opens", min_value=0, value=1)

        inquiry_message = st.text_area("Inquiry message (free text — this is what the LLM reads)",
                                        placeholder="e.g. We're ready to buy and have budget approved...")
        submitted = st.form_submit_button("Score this lead", use_container_width=True)

    if submitted:
        lead = dict(company_size=company_size, industry=industry, job_title=job_title,
                    budget_usd=budget_usd, source=source, pages_visited=pages_visited,
                    time_on_site_min=time_on_site_min, email_opens=email_opens,
                    urgency=urgency, inquiry_message=inquiry_message)
        with st.spinner("Scoring lead..."):
            result = score_lead(lead)

        decision_color = {"Qualified": "green", "Needs Review": "orange", "Not Qualified": "red"}
        st.markdown(f"### Result: :{decision_color[result['decision']]}[{result['decision']}]")
        st.metric("Final Hybrid Score", f"{result['final_score']} / 100")

        c1, c2 = st.columns(2)
        with c1:
            st.write("**ML classifier**")
            st.write(f"P(qualified): {result.get('ml_probability')}")
        with c2:
            st.write("**LLM assessment**")
            st.write(f"Intent score: {result.get('llm_intent_score')} ({result.get('llm_tag')})")
            st.write(f"Reasoning: {result.get('llm_reasoning')}")

        if result["degraded"]:
            st.warning(f"⚠️ Degraded mode: {result['notes']}")

        with st.expander("Raw output"):
            st.json(result)

# ---------------- Batch tab ----------------
with tab_batch:
    st.write("Upload a CSV with the same columns as the training data "
             "(company_size, industry, job_title, budget_usd, source, "
             "pages_visited, time_on_site_min, email_opens, urgency, inquiry_message).")
    uploaded = st.file_uploader("Upload leads CSV", type="csv")
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            if df.empty:
                st.error("The uploaded CSV has no rows.")
            else:
                with st.spinner(f"Scoring {len(df)} leads..."):
                    results = [score_lead(row.to_dict()) for _, row in df.iterrows()]
                out_df = pd.concat([df.reset_index(drop=True), pd.DataFrame(results)], axis=1)
                st.success(f"Scored {len(out_df)} leads.")
                st.dataframe(out_df[["decision", "final_score", "ml_probability",
                                      "llm_intent_score", "degraded"]])
                st.download_button("Download scored CSV", out_df.to_csv(index=False),
                                    file_name="scored_leads.csv", mime="text/csv")
        except Exception as e:
            st.error(f"Couldn't process this file: {e}")

# ---------------- About tab ----------------
with tab_about:
    st.markdown("""
**How it works:** a scikit-learn RandomForest scores structured fields
(company size, budget, title, urgency, engagement); an LLM reads the free-text
inquiry message and scores buying intent. The two are blended 60/40, or
85/15 if the LLM call fails or the message is empty (degraded mode).

**Limitations:**
- Trained on synthetic data — real-world performance will differ once
  retrained on actual CRM exports.
- ML accuracy (~65%, ROC-AUC ~0.72) reflects a deliberately noisy,
  realistic labeling process, not a production-ready ceiling.
- LLM scoring quality depends entirely on prompt design and the chosen
  model; no ground-truth intent labels exist to benchmark it against.

**What would improve it next:**
- Replace synthetic data with real historical CRM data + actual sales outcomes.
- Add SHAP explanations for the ML side.
- Cache LLM calls per message hash to cut cost on repeat submissions.
- A/B test the 60/40 weighting against actual conversion data.
""")
