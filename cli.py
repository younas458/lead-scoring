"""
cli.py
------
Command-line interface so a non-technical person can try the AI Lead
Scoring & Qualification Model without touching Python. Two modes:

  1. Interactive single-lead scoring:
        python cli.py
  2. Batch scoring from a CSV (same schema as data/leads.csv):
        python cli.py --batch path/to/leads.csv --out scored_leads.csv
"""

import argparse
import sys
import pandas as pd

from hybrid_scorer import score_lead


def prompt(text, default=None, cast=str):
    suffix = f" [{default}]" if default is not None else ""
    raw = input(f"{text}{suffix}: ").strip()
    if raw == "" and default is not None:
        return default
    if raw == "":
        return "" if cast is str else 0
    try:
        return cast(raw)
    except ValueError:
        print(f"  Couldn't parse '{raw}' as {cast.__name__}, using default.")
        return default if default is not None else (0 if cast != str else "")


def interactive_mode():
    print("=== AI Lead Scoring & Qualification Model (CLI) ===")
    print("Press Enter to accept defaults / leave a field blank for edge-case testing.\n")

    lead = {
        "company_size": prompt("Company size (employees)", 50, int),
        "industry": prompt("Industry (SaaS/E-commerce/Healthcare/Finance/Other)", "SaaS"),
        "job_title": prompt("Contact title (C-Level/VP/Director/Manager/Other)", "Manager"),
        "budget_usd": prompt("Stated budget in USD (0 if none)", 0, int),
        "source": prompt("Lead source (Referral/Organic Search/Paid Ads/etc.)", "Organic Search"),
        "pages_visited": prompt("Pages visited on site", 3, int),
        "time_on_site_min": prompt("Time on site (minutes)", 3.0, float),
        "email_opens": prompt("Email opens", 1, int),
        "urgency": prompt("Urgency (low/medium/high)", "medium"),
        "inquiry_message": prompt("Inquiry message (free text, can be blank)", ""),
    }

    print("\nScoring...\n")
    result = score_lead(lead)
    print_result(result)


def print_result(result):
    print(f"  Final Score     : {result['final_score']} / 100")
    print(f"  Decision        : {result['decision']}")
    print(f"  ML probability  : {result.get('ml_probability')}")
    print(f"  LLM intent score: {result.get('llm_intent_score')} ({result.get('llm_tag')})")
    print(f"  LLM reasoning   : {result.get('llm_reasoning')}")
    print(f"  Degraded mode   : {result['degraded']}  ({result.get('notes')})")


def batch_mode(in_path, out_path):
    df = pd.read_csv(in_path)
    results = []
    for _, row in df.iterrows():
        lead = row.to_dict()
        res = score_lead(lead)
        res["lead_id"] = lead.get("lead_id", "")
        results.append(res)
    out_df = pd.DataFrame(results)
    out_df.to_csv(out_path, index=False)
    print(f"Scored {len(out_df)} leads -> {out_path}")
    print(out_df["decision"].value_counts())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI Lead Scoring & Qualification Model CLI")
    parser.add_argument("--batch", help="Path to a CSV of leads to score in bulk")
    parser.add_argument("--out", default="scored_leads.csv", help="Output CSV path for --batch mode")
    args = parser.parse_args()

    if args.batch:
        batch_mode(args.batch, args.out)
    else:
        try:
            interactive_mode()
        except (EOFError, KeyboardInterrupt):
            print("\nCancelled.")
            sys.exit(0)
