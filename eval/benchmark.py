"""Measure speed and token use on the fictional messages and documents, one request at a time.

Run from the project root, with the local model already served:

    python eval/benchmark.py
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))

from openai import APIConnectionError

from server import CALLS, VLLM_MODEL, VLLM_URL, classify_document, classify_request, summarize_calls


def report(name, calls):
    stats = summarize_calls(calls)
    count = stats["calls"]
    print(f"\n{name}: {count} requests")
    for label, key, unit in (
        ("Time to first token", "time_to_first_token_s", "s"),
        ("Latency", "latency_s", "s"),
        ("Output speed", "output_tokens_per_s", "tokens/s"),
    ):
        value = stats[key]
        text = f"median {value['median']} {unit}, slowest 5% {value['slowest_5%']} {unit}" if value else "not measurable"
        print(f"  {label + ':':<21}{text}")
    print(f"  {'Tokens per request:':<21}{stats['input_tokens'] / count:.0f} in, {stats['output_tokens'] / count:.0f} out")
    print(f"  {'Tokens in total:':<21}{stats['input_tokens']} in, {stats['output_tokens']} out")


def main():
    messages = [case["message"] for case in json.loads((HERE / "messages.json").read_text(encoding="utf-8"))]
    documents = list(json.loads((HERE / "documents.json").read_text(encoding="utf-8")))

    try:
        classify_request("Bonjour")  # warm-up, not counted
        print(f"Model: {VLLM_MODEL}")
        for name, tool, inputs in (("classify_request", classify_request, messages),
                                   ("classify_document", classify_document, documents)):
            CALLS.clear()
            for value in inputs:
                tool(value)
            report(name, list(CALLS))
    except APIConnectionError:
        sys.exit(f"No model reachable at {VLLM_URL}: start it first (see readme.md).")


if __name__ == "__main__":
    main()
