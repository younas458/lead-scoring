"""
llm_assessment.py
------------------
The qualitative half of the hybrid model. Sends the lead's free-text
inquiry message (+ light structured context) to an LLM via OpenRouter
and asks for a 0-100 "intent score" plus a short reasoning string and
a normalized tag (hot / warm / cold).

Design notes:
- API key is read from the environment (.env), never hardcoded, never
  sent to the frontend. See .env.example.
- If the message is empty/whitespace (edge case), we skip the LLM call
  entirely and return a deterministic low-confidence fallback -- calling
  an LLM on empty input wastes a request and produces meaningless output.
- If the API call fails (timeout, bad key, rate limit, malformed JSON
  response) we catch it, log a warning, and fall back to a neutral
  score of 50 with confidence="low" and the error reason attached, so
  the hybrid scorer can still produce a usable final result instead of
  crashing the whole pipeline.
"""

import os
import json
import requests
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL_NAME = os.getenv("LLM_MODEL", "anthropic/claude-3.5-haiku")

SYSTEM_PROMPT = """You are a B2B sales qualification assistant. Given a lead's \
inquiry message and basic context, assess buying intent.

Return ONLY valid JSON, no markdown, no preamble, in this exact shape:
{"intent_score": <integer 0-100>, "tag": "hot"|"warm"|"cold", "reasoning": "<one short sentence>"}

Guidelines:
- 80-100 (hot): explicit purchase intent, urgency, budget mentioned, decision-maker language
- 40-79 (warm): genuine interest, evaluating options, no immediate urgency
- 0-39 (cold): research-only, students, no budget, vague/low-effort inquiries
"""


def _fallback(reason: str, confidence: str = "low") -> dict:
    return {
        "intent_score": 50,
        "tag": "warm",
        "reasoning": f"Fallback used ({reason}).",
        "confidence": confidence,
        "source": "fallback",
    }


def assess_lead(inquiry_message: str, job_title: str = "", industry: str = "",
                 timeout: int = 15) -> dict:
    """
    Returns dict: {intent_score, tag, reasoning, confidence, source}
    Never raises -- all failure modes are caught and returned as a
    labeled fallback so callers can handle them uniformly.
    """
    # --- Edge case: empty / whitespace-only / NaN (non-string) message ---
    if not isinstance(inquiry_message, str) or not inquiry_message.strip():
        return {
            "intent_score": 20,
            "tag": "cold",
            "reasoning": "No message provided; treated as low-intent by default.",
            "confidence": "low",
            "source": "rule_based_empty_input",
        }

    # --- Edge case: no API key configured ---
    if not OPENROUTER_API_KEY:
        return _fallback("no OPENROUTER_API_KEY set in environment")

    user_content = (
        f"Job title: {job_title or 'unknown'}\n"
        f"Industry: {industry or 'unknown'}\n"
        f"Inquiry message: \"{inquiry_message.strip()}\""
    )

    try:
        response = requests.post(
            OPENROUTER_URL,
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": MODEL_NAME,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
                "temperature": 0.2,
                "max_tokens": 200,
            },
            timeout=timeout,
        )
        response.raise_for_status()
        data = response.json()
        raw_text = data["choices"][0]["message"]["content"].strip()
        raw_text = raw_text.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(raw_text)

        score = int(parsed.get("intent_score", 50))
        score = max(0, min(100, score))  # clamp defensively

        return {
            "intent_score": score,
            "tag": parsed.get("tag", "warm"),
            "reasoning": parsed.get("reasoning", ""),
            "confidence": "high",
            "source": "llm",
        }

    except requests.exceptions.Timeout:
        return _fallback("LLM request timed out")
    except requests.exceptions.RequestException as e:
        return _fallback(f"LLM request error: {e}")
    except (KeyError, IndexError):
        return _fallback("unexpected LLM response structure")
    except json.JSONDecodeError:
        return _fallback("LLM did not return valid JSON")
    except Exception as e:  # noqa: BLE001 - last-resort safety net
        return _fallback(f"unexpected error: {e}")


if __name__ == "__main__":
    # quick manual test (requires OPENROUTER_API_KEY in .env to hit the real API)
    tests = [
        ("We are ready to buy, budget is approved, need a demo this week.", "VP", "SaaS"),
        ("just researching, not sure if we need this", "Student", "Education"),
        ("", "", ""),
    ]
    for msg, title, industry in tests:
        print(msg[:40] or "(empty)", "->", assess_lead(msg, title, industry))
