"""Recalculate per-shape timings from one or more Elephas benchmark runs."""

import argparse
import json
import math
import statistics
from pathlib import Path


def rows(reports):
    if not reports:
        raise ValueError("Supply at least one benchmark result")
    expected = {k: reports[0][k] for k in ("device", "capability", "torch", "cuda_build", "transformers",
                                            "packer", "embed_revision", "rerank_revision")}
    for run in reports:
        if not all(run[k] == v for k, v in expected.items()) or run["score_cache"] is not False:
            raise ValueError("Compare runs with the same runtime and score caching disabled")
        if len(run["cases"]) != 6 or run["new_shape_checks"] != 2:
            raise ValueError("Incomplete run")
    for cases in zip(*(r["cases"] for r in reports), strict=True):
        first = cases[0]
        name, shape = first["tower"], first["shape_batch_tokens_padded"]
        for case, run in zip(cases, reports, strict=True):
            if case["tower"] != name or case["shape_batch_tokens_padded"] != shape:
                raise ValueError("The input shapes differ across runs")
            if len(case["paired_ms_eager_replay"]) != case["matching_pairs"] or case["matching_pairs"] != run["runs_per_case"]:
                raise ValueError("Incomplete pair set")
        pairs = [pair for case in cases for pair in case["paired_ms_eager_replay"]]
        if not pairs or any(len(pair) != 2 or any(not math.isfinite(v) or v <= 0 for v in pair) for pair in pairs):
            raise ValueError("Invalid timing")
        left, right = zip(*pairs, strict=True)
        a, b = statistics.median(left), statistics.median(right)
        index = math.ceil(0.95 * len(pairs)) - 1
        yield {
            "call": name, "shape": shape, "pairs": len(pairs),
            "p50_ms": [a, b], "p95_ms": [sorted(left)[index], sorted(right)[index]],
            "reduction_percent": (1 - b / a) * 100,
        }


def main():
    default = Path(__file__).resolve().parents[1] / "docs" / "benchmarks" / "cuda-graphs-gb10.json"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="*", default=[default])
    runs = []
    for filename in parser.parse_args().files:
        data = json.loads(filename.read_text(encoding="utf-8"))
        runs.extend(data if isinstance(data, list) else [data])
    for row in rows(runs):
        batch, width, padded = row["shape"]
        median_a, median_b = row["p50_ms"]
        tail_a, tail_b = row["p95_ms"]
        print(f"| {row['call'].title()} | {batch} × {width} | {'Yes' if padded else 'No'} "
              f"| {median_a:.2f} | {median_b:.2f} | {tail_a:.2f} | {tail_b:.2f} "
              f"| {row['reduction_percent']:.1f}% |")
    cases = [c for run in runs for c in run["cases"]]
    timings = [c["capture_call_ms"] for c in cases]
    payoff = [c["estimated_replays_to_break_even"] for c in cases]
    print("Matched pairs", sum(c["matching_pairs"] for c in cases))
    print("Capture call in ms", min(timings), max(timings))
    if all(n is not None for n in payoff):
        print("Estimated replays to break even", min(payoff), max(payoff))
    print("Extra reserved MiB per process", [sum(c["extra_reserved_mib"] for c in r["cases"]) for r in runs])


if __name__ == "__main__":
    main()
