"""Measure how well classify_request sorts the fictional messages in messages.json.

Run from the project root, with the local model already served:

    python eval/evaluate.py
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))

from openai import APIConnectionError

from server import CATEGORIES, VLLM_MODEL, VLLM_URL, classify_request


def main():
    cases = json.loads((HERE / "messages.json").read_text(encoding="utf-8"))
    category_ok = urgency_ok = invalid = 0
    urgent_total = urgent_found = 0
    mistakes = []

    for number, case in enumerate(cases, start=1):
        print(f"\rMessage {number}/{len(cases)}", end="", flush=True)
        try:
            result = classify_request(case["message"])
        except APIConnectionError:
            sys.exit(f"No model reachable at {VLLM_URL}: start it first (see readme.md).")

        category = str(result.get("category", "")).strip().lower()
        urgency = str(result.get("urgency", "")).strip().lower()

        category_ok += category == case["category"]
        urgency_ok += urgency == case["urgency"]
        invalid += category not in CATEGORIES
        if case["urgency"] == "high":
            urgent_total += 1
            urgent_found += urgency == "high"
        if category != case["category"] or urgency != case["urgency"]:
            mistakes.append((case, category, urgency))

    print()
    total = len(cases)
    print(f"Model: {VLLM_MODEL}")
    print(f"Category correct:        {category_ok}/{total} ({category_ok / total:.0%})")
    print(f"Urgency correct:         {urgency_ok}/{total} ({urgency_ok / total:.0%})")
    print(f"Emergencies detected:    {urgent_found}/{urgent_total}")
    print(f"Categories not in list:  {invalid}/{total}")

    if mistakes:
        print("\nMistakes (expected -> got):")
        for case, category, urgency in mistakes:
            print(f"- {case['message']}")
            print(f"    {case['category']} / {case['urgency']} -> {category} / {urgency}")


if __name__ == "__main__":
    main()
