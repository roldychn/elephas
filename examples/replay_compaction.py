"""Grade saved answers offline or replay the same 20 questions on your own model."""

import argparse
import json
import statistics
import tempfile
from pathlib import Path

import check_agent_amplification as bench

DATA = Path(__file__).resolve().parents[1] / "docs" / "benchmarks"


def check(report):
    cases = report["cases"]
    if len(cases) != len(bench.EVAL_CASES):
        raise ValueError("Incomplete result file")
    for case, row in zip(bench.EVAL_CASES, cases, strict=True):
        if case["id"] != row["id"] or row["passed"] != bench.grade_case(case, row["answer"]):
            raise ValueError(f"Grade mismatch for {row['id']}")
    score = sum(row["passed"] for row in cases)
    tokens = round(statistics.mean(row["prompt_tokens"] for row in cases), 1)
    if (report["summary"]["overall_pass"] != f"{score}/{len(cases)}"
            or report["summary"]["avg_prompt_tokens"] != tokens):
        raise ValueError("Aggregate mismatch")
    print(f"{score}/{len(cases)}, mean input {tokens} tokens")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", help="OpenAI-compatible API base, including /v1")
    parser.add_argument("--model")
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--prepared", type=Path, help="JSON exported by check_handoff_evidence.py")
    args = parser.parse_args()
    baseline = json.loads((DATA / "qwen-before.json").read_text(encoding="utf-8"))
    if not args.base_url and not args.model and not args.prepared:
        for mode, report in baseline["details"].items():
            print(mode, end=" ")
            check(report)
        print("candidate", end=" ")
        check(json.loads((DATA / "qwen-after.json").read_text(encoding="utf-8")))
        print("candidate + GB10 evidence", end=" ")
        check(json.loads((DATA / "qwen-gb10.json").read_text(encoding="utf-8")))
        return
    if not args.base_url or not args.model:
        parser.error("supply both --model and --base-url")
    prepared = None
    if args.prepared:
        rows = json.loads(args.prepared.read_text(encoding="utf-8"))["cases"]
        prepared = {row["id"]: row for row in rows}
        if len(rows) != len(bench.EVAL_CASES) or set(prepared) != {case["id"] for case in bench.EVAL_CASES}:
            parser.error("Expected one prepared brief per evaluation question")
    with tempfile.TemporaryDirectory() as tmp:
        book = bench.Notebook(Path(tmp) / "replay.sqlite")
        bench.populate_notebook(book)
        report = bench.evaluate_mode(
            "compaction_plus_elephas", base_url=args.base_url, model=args.model,
            full_transcript="", window_transcript="", compaction_summary=baseline["compaction_summary"],
            elephas_url=None, book=book, engine=None, max_tokens=640, disable_thinking=args.disable_thinking,
            prepared=prepared,
        )
    check(report)
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
