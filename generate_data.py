"""
generate_data.py
-----------------
Generates a synthetic but realistic "inbound lead form submission" dataset
for the AI Lead Scoring & Qualification Model.

Why synthetic data?
Real lead-gen datasets (Salesforce/HubSpot exports) are proprietary and rarely
public. To keep this project reproducible and free of licensing issues, we
simulate leads using rules that mirror real B2B SaaS qualification logic
(company size, budget, urgency, title seniority, engagement, and a free-text
inquiry message). The label (qualified/not) is generated from a weighted
combination of these signals PLUS random noise, so the classification task
is realistic (not perfectly separable) rather than trivial.

Run:
    python generate_data.py
Output:
    data/leads.csv  (1000 rows)
"""

import numpy as np
import pandas as pd
import random

random.seed(42)
np.random.seed(42)

N = 1000

INDUSTRIES = ["SaaS", "E-commerce", "Healthcare", "Finance", "Manufacturing",
              "Education", "Real Estate", "Logistics", "Retail", "Other"]

SOURCES = ["Organic Search", "Paid Ads", "Referral", "LinkedIn", "Webinar",
           "Cold Outreach", "Content Download", "Event"]

TITLES = {
    "C-Level": 5, "VP": 4, "Director": 3.5, "Manager": 2.5,
    "Team Lead": 2, "Individual Contributor": 1, "Student": 0.5, "Other": 1
}

HIGH_INTENT_PHRASES = [
    "we are looking to purchase", "ready to buy", "need a demo this week",
    "comparing vendors and want pricing", "our budget is approved",
    "urgent requirement", "looking to switch from our current provider",
    "can we schedule a call this week", "decision maker here",
]
LOW_INTENT_PHRASES = [
    "just researching options", "not sure if we need this yet",
    "student working on a project", "curious about your product",
    "no budget allocated right now", "just browsing", "maybe next year",
    "can you send more information", "not the right time for us",
]
NEUTRAL_PHRASES = [
    "interested in learning more", "want to understand pricing tiers",
    "evaluating this for our team", "checking feature compatibility",
    "following up on a previous conversation",
]


def make_message(intent_bucket):
    if intent_bucket == "high":
        phrase = random.choice(HIGH_INTENT_PHRASES)
    elif intent_bucket == "low":
        phrase = random.choice(LOW_INTENT_PHRASES)
    else:
        phrase = random.choice(NEUTRAL_PHRASES)
    fillers = [
        "Hi team,", "Hello,", "Hey there,", "To whom it may concern,",
    ]
    closers = [
        "Let me know next steps.", "Thanks!", "Looking forward to hearing back.",
        "Appreciate your time.", "",
    ]
    return f"{random.choice(fillers)} {phrase}. {random.choice(closers)}".strip()


rows = []
for i in range(N):
    company_size = int(np.random.choice(
        [5, 25, 75, 200, 600, 2000, 8000],
        p=[0.15, 0.2, 0.2, 0.15, 0.13, 0.1, 0.07]
    ) * np.random.uniform(0.8, 1.2))

    budget_declared = np.random.choice([0, 1], p=[0.55, 0.45])  # did they state a budget
    budget_usd = int(np.random.choice([0, 500, 2000, 10000, 50000, 150000],
                                       p=[0.3, 0.2, 0.2, 0.15, 0.1, 0.05])) if budget_declared else 0

    title = np.random.choice(list(TITLES.keys()),
                              p=[0.05, 0.1, 0.15, 0.25, 0.15, 0.2, 0.05, 0.05])
    title_weight = TITLES[title]

    industry = random.choice(INDUSTRIES)
    source = np.random.choice(SOURCES, p=[0.2, 0.15, 0.15, 0.15, 0.1, 0.05, 0.15, 0.05])

    pages_visited = max(1, int(np.random.exponential(4)))
    time_on_site_min = round(max(0.2, np.random.exponential(3)), 1)
    email_opens = np.random.poisson(1.5)

    urgency = np.random.choice(["low", "medium", "high"], p=[0.4, 0.35, 0.25])
    urgency_score = {"low": 1, "medium": 2, "high": 3}[urgency]

    # underlying latent "intent" bucket drives the free-text message
    intent_roll = np.random.rand()
    if intent_roll < 0.3:
        intent_bucket = "high"
    elif intent_roll < 0.65:
        intent_bucket = "neutral"
    else:
        intent_bucket = "low"
    message = make_message(intent_bucket)

    # ---- latent qualification score (ground truth generator) ----
    score = 0
    score += np.log1p(company_size) * 1.1
    score += np.log1p(budget_usd) * 1.3
    score += title_weight * 2.2
    score += urgency_score * 2.0
    score += pages_visited * 0.4
    score += email_opens * 0.6
    score += {"high": 6, "neutral": 1, "low": -5}[intent_bucket]
    score += {"Referral": 3, "Webinar": 2, "LinkedIn": 1.5, "Content Download": 1,
              "Organic Search": 1, "Paid Ads": 0, "Cold Outreach": -1, "Event": 2}[source]
    score += np.random.normal(0, 4)  # noise

    prob = 1 / (1 + np.exp(-(score - 22) / 5))  # sigmoid -> probability qualified
    qualified = int(np.random.rand() < prob)

    rows.append({
        "lead_id": f"L{i+1:04d}",
        "company_size": company_size,
        "industry": industry,
        "job_title": title,
        "budget_usd": budget_usd,
        "source": source,
        "pages_visited": pages_visited,
        "time_on_site_min": time_on_site_min,
        "email_opens": email_opens,
        "urgency": urgency,
        "inquiry_message": message,
        "qualified": qualified,
    })

df = pd.DataFrame(rows)

# Inject a few edge cases on purpose (empty message, missing budget, extreme values)
df.loc[3, "inquiry_message"] = ""
df.loc[7, "company_size"] = np.nan
df.loc[12, "inquiry_message"] = "   "
df.loc[20, "company_size"] = 999999

df.to_csv("data/leads.csv", index=False)
print(f"Generated data/leads.csv with {len(df)} rows")
print(df["qualified"].value_counts(normalize=True).rename("class_balance"))
