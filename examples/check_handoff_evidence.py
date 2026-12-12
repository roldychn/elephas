"""Inspect what the CPU or Blackwell backend gives the agent on the same handoff."""

import argparse
import json
import tempfile
from pathlib import Path

import check_agent_amplification as bench


def run(engine=None):
    path = Path(__file__).resolve().parents[1] / "docs/benchmarks/qwen-before.json"
    summary = json.loads(path.read_text(encoding="utf-8"))["compaction_summary"]
    with tempfile.TemporaryDirectory() as tmp:
        book = bench.Notebook(Path(tmp) / "handoff.sqlite")
        bench.populate_notebook(book)
        if engine:
            engine.sync(book)
        cases = []
        for case in bench.EVAL_CASES:
            recovered, ms = bench.retrieve_resume(case["query"], summary=summary, book=book, engine=engine)
            pack = recovered["context_pack"]
            cases.append({
                "id": case["id"],
                "query": case["query"],
                "kind": case["kind"],
                "abstained": pack["abstained"],
                "matched": [item["title"] for item in pack["evidence"]],
                "standing": [item["title"] for item in pack["pinned_constraints"]],
                "brief": recovered["resume_brief"],
                "elapsed_ms": ms,
            })
    return {"runtime": engine.runtime if engine else "CPU FTS5", "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    engine = None
    if args.gpu:
        from elephas.semantic import Semantic

        engine = Semantic()
    print(json.dumps(run(engine), ensure_ascii=False, indent=2))
