#!/usr/bin/env python3
"""Audit benchmark predictions to eliminate self-judge bias.

Separates deterministic matches (exact substring / adversarial rules) from
LLM-judged non-exact cases, computes cross-judge agreement & Cohen's kappa
when an independent audit file is provided, and exports failure-mode attribution.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def cohens_kappa(pairs: list[tuple[bool, bool]]) -> float:
    n = len(pairs)
    if n == 0:
        return 1.0
    po = sum(1 for a, b in pairs if a == b) / n
    a_yes = sum(1 for a, _ in pairs if a) / n
    b_yes = sum(1 for _, b in pairs if b) / n
    pe = a_yes * b_yes + (1 - a_yes) * (1 - b_yes)
    if abs(1.0 - pe) < 1e-9:
        return 1.0 if abs(po - 1.0) < 1e-9 else 0.0
    return round((po - pe) / (1.0 - pe), 4)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions", type=Path)
    p.add_argument("--export-non-exact", type=Path, help="dump non-exact LLM-judged items for independent auditing")
    p.add_argument("--independent-grades", type=Path, help="JSON map {key: bool} from an independent cross-family judge")
    args = p.parse_args()

    preds = json.loads(args.predictions.read_text(encoding="utf-8"))
    non_exact = []
    stats = Counter()

    for rec in preds:
        qid = rec.get("uid") or rec.get("question_id")
        cat = rec.get("category_name") or rec.get("question_type")
        is_adv = rec.get("category") == 5
        for rname, r in rec.get("regimes", {}).items():
            stats["total"] += 1
            if is_adv:
                stats["deterministic_adversarial"] += 1
            elif r.get("exact_match"):
                stats["deterministic_exact"] += 1
            else:
                stats["llm_judged"] += 1
                non_exact.append(
                    {
                        "key": f"{qid}::{rname}",
                        "qid": qid,
                        "regime": rname,
                        "category": cat,
                        "question": rec["question"],
                        "gold": rec["gold"],
                        "pred": r["pred"],
                        "primary_judge": bool(r["correct"]),
                        "token_f1": r.get("token_f1", 0.0),
                    }
                )

    print("Audit breakdown:", dict(stats))
    if args.export_non_exact:
        args.export_non_exact.write_text(json.dumps(non_exact, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Exported {len(non_exact)} non-exact items to {args.export_non_exact}")

    if args.independent_grades and args.independent_grades.is_file():
        indep = json.loads(args.independent_grades.read_text(encoding="utf-8"))
        pairs = []
        disagreements = []
        adjusted_counts = Counter()
        totals = Counter()
        for rec in preds:
            qid = rec.get("uid") or rec.get("question_id")
            for rname, r in rec.get("regimes", {}).items():
                key = f"{qid}::{rname}"
                totals[rname] += 1
                primary = bool(r["correct"])
                if key in indep:
                    alt = bool(indep[key])
                    pairs.append((primary, alt))
                    if primary != alt:
                        disagreements.append({"key": key, "primary": primary, "independent": alt, "gold": rec["gold"], "pred": r["pred"][:160]})
                    adjusted_counts[rname] += int(alt)
                else:
                    adjusted_counts[rname] += int(primary)
        agree = sum(1 for a, b in pairs if a == b)
        print(
            f"Independent cross-family audit: {agree}/{len(pairs)} agree "
            f"({agree/max(1,len(pairs))*100:.1f}%), Cohen's kappa={cohens_kappa(pairs)}, "
            f"disagreements={len(disagreements)}"
        )
        print("Independent-judge-adjusted accuracies:")
        for rname in sorted(totals):
            c, t = adjusted_counts[rname], totals[rname]
            print(f"  {rname}: {c}/{t} ({c/max(1,t)*100:.1f}%)")


if __name__ == "__main__":
    main()
