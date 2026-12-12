"""Pressure-test the rendered resume brief. No model, network or existing notebook required."""

import argparse
import json
import tempfile
from pathlib import Path

from elephas.context_pack import build_resume_pack, estimate_tokens
from elephas.store import Notebook

# The task keyword only matches a distractor. Every pin must survive even
# when the top FTS result and the checkpoint cannot both fit in the budget.
PINS = [
    "Never publish without an editor.",
    "Use 44.1 kHz for the audio master.",
    "只允许在周三进行数据库维护。",
    "结算时保留两位小数，不允许向上取整。",
]


def run():
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, rule in enumerate(PINS):
            for length in (40, 1200, 9600):
                book = Notebook(Path(tmp) / f"{i}-{length}.sqlite")
                book.remember(title="Policy", quote=rule, source="decision", pinned=True)
                book.remember(title="Telemetry", quote="Telemetry " + "event " * (length // 6), source="log")
                book.save_checkpoint(topic="release", goal="Prepare release", rejected=["debug " * 80] * 4)
                for budget in (128, 256, 512):
                    report = build_resume_pack(book, "telemetry", topic="release", token_budget=budget)
                    brief = report["resume_brief"]
                    used = estimate_tokens(brief)
                    results.append(dict(pin=i, distractor_chars=length // 6 * 6 + 10, budget=budget,
                                        estimated=used, within_budget=used <= budget, kept=rule in brief))
    return {
        "total": len(results),
        "kept": sum(r["kept"] for r in results),
        "within_budget": sum(r["within_budget"] for r in results),
        "both": sum(r["kept"] and r["within_budget"] for r in results),
        "cases": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    data = run()
    print(json.dumps(data if args.json else {k: v for k, v in data.items() if k != "cases"}, indent=2))
    if data["both"] != data["total"]:
        raise SystemExit(1)
