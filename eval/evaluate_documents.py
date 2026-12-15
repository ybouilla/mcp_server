"""Measure how well the local model recognises the fictional documents listed in documents.json.

Each document is tested twice: as it is, then without its first line, because the title often gives the answer away.

    python eval/evaluate_documents.py
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))

from openai import APIConnectionError

from server import DOCUMENTS_DIR, VLLM_MODEL, VLLM_URL, document_type


def without_title(text):
    """Drop the first non-empty line."""
    return text.lstrip().partition("\n")[2]


def main():
    expected = json.loads((HERE / "documents.json").read_text(encoding="utf-8"))
    print(f"Model: {VLLM_MODEL}")

    for label, transform in (("With title", str), ("Without title", without_title)):
        mistakes = []
        for filename, wanted in expected.items():
            text = (DOCUMENTS_DIR / filename).read_text(encoding="utf-8")
            try:
                got = document_type(transform(text))
            except APIConnectionError:
                sys.exit(f"No model reachable at {VLLM_URL}: start it first (see readme.md).")
            if got != wanted:
                mistakes.append(f"    {filename}: {wanted} -> {got}")
        print(f"{label}: {len(expected) - len(mistakes)}/{len(expected)} correct")
        print("\n".join(mistakes)) if mistakes else None


if __name__ == "__main__":
    main()
