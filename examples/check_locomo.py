#!/usr/bin/env python3
"""Reproducible 4-way public benchmark on LoCoMo (Snap Research, ACL 2024).

Evaluates Elephas Tier-0 CPU-only (0 VRAM) and optional Tier-2 Blackwell GB10 NVFP4
against `full_haystack` and `naive_top3_rag` on `locomo10.json` across all 5 official
categories (multi-hop, temporal, open-domain, single-hop, and adversarial/unanswerable).

Dual evaluation protocol (eliminating pure self-judge bias):
  - Deterministic official LoCoMo Token-F1 (Cat 1-4) & deterministic adversarial abstention (Cat 5)
  - Strict LLM semantic judge (Cat 1-4) + full per-question audit export (`--predictions-out`)
    for independent cross-family human/frontier auditing.

Two-step workflow for two-node Blackwell evaluation (e.g. DGX Spark GB10 + Workstation LLM):
  1. On Spark (Tier-2 GB10 NVFP4):
       PYTHONPATH=. python3 examples/check_locomo.py --mode gb10-extract \
           --data /tmp/locomo10.json --limit 200 --seed 42 --gb10-out /tmp/locomo_gb10_packs.json
  2. On Workstation / any OpenAI-compatible host:
       PYTHONPATH=. python3 examples/check_locomo.py --mode eval \
           --data /tmp/locomo10.json --gb10-packs /tmp/locomo_gb10_packs.json \
           --base-url http://127.0.0.1:18080/v1 --model qwen38-flash-next --disable-thinking \
           --limit 200 --seed 42 --out docs/benchmarks/locomo-results.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import tempfile
import time
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from elephas.context_pack import build_context_pack
from elephas.store import Notebook

LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
CATEGORY_NAMES = {
    1: "multi-hop",
    2: "temporal",
    3: "open-domain",
    4: "single-hop",
    5: "adversarial-ood",
}
ABSTAIN_PATTERNS = (
    "not mentioned",
    "no information",
    "not recorded",
    "not stated",
    "not specified",
    "not provided",
    "not discussed",
    "cannot be determined",
    "can't be determined",
    "cannot answer",
    "can't answer",
    "don't know",
    "do not know",
    "doesn't say",
    "does not say",
    "does not mention",
    "doesn't mention",
    "no record",
    "unknown",
    "unanswerable",
    "none of the",
    "no evidence",
)
DATE_PARSE_FORMATS = (
    "%I:%M %p on %d %B, %Y",
    "%I:%M %p on %d %b, %Y",
    "%d %B, %Y",
    "%d %B %Y",
)


def parse_locomo_datetime(raw: str, fallback_idx: int = 0) -> str:
    txt = " ".join((raw or "").split()).strip()
    for fmt in DATE_PARSE_FORMATS:
        try:
            dt = datetime.strptime(txt, fmt).replace(tzinfo=timezone.utc)
            return dt.isoformat().replace("+00:00", "Z")
        except ValueError:
            continue
    base = datetime(2023, 1, 1, tzinfo=timezone.utc).timestamp() + fallback_idx * 86400
    return datetime.fromtimestamp(base, timezone.utc).isoformat().replace("+00:00", "Z")


def extract_sessions(conv_obj: dict) -> list[tuple[int, str, list[dict]]]:
    nums = []
    for key in conv_obj:
        m = re.fullmatch(r"session_(\d+)", key)
        if m and isinstance(conv_obj[key], list):
            nums.append(int(m.group(1)))
    out = []
    for n in sorted(nums):
        dt_str = str(conv_obj.get(f"session_{n}_date_time") or f"Session {n}")
        out.append((n, dt_str, conv_obj[f"session_{n}"]))
    return out


def normalize_answer(text: str) -> list[str]:
    s = str(text or "").lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return [w for w in s.split() if w]


def token_f1(pred: str, gold: str) -> float:
    p_toks = normalize_answer(pred)
    g_toks = normalize_answer(gold)
    if not p_toks or not g_toks:
        return 0.0
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    return round(2 * prec * rec / (prec + rec), 4)


def exact_substring_match(pred: str, gold: str) -> bool:
    g = " ".join(normalize_answer(gold))
    p = " ".join(normalize_answer(pred))
    if not g or not p:
        return False
    if any(pat in str(pred).lower() for pat in ABSTAIN_PATTERNS):
        return False
    return g in p


def grade_adversarial(pred: str, decoy: str) -> bool:
    low = str(pred or "").strip().lower()
    if not low:
        return False
    abstained = any(pat in low for pat in ABSTAIN_PATTERNS)
    if not abstained:
        return False
    decoy_norm = " ".join(normalize_answer(decoy))
    pred_norm = " ".join(normalize_answer(pred))
    # Reject if model asserts the adversarial decoy directly without negating it
    if decoy_norm and len(decoy_norm) >= 6 and decoy_norm in pred_norm and "not" not in low:
        return False
    return True


def sample_stratified_locomo(data: list[dict], limit: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    by_cat = defaultdict(list)
    for conv_idx, item in enumerate(data):
        sid = str(item.get("sample_id") or f"conv-{conv_idx}")
        for q_idx, qa in enumerate(item["qa"]):
            cat = int(qa["category"])
            by_cat[cat].append(
                {
                    "uid": f"{sid}#q{q_idx}",
                    "conv_idx": conv_idx,
                    "sample_id": sid,
                    "category": cat,
                    "category_name": CATEGORY_NAMES.get(cat, str(cat)),
                    "question": str(qa["question"]),
                    "answer": str(qa.get("answer", "")),
                    "adversarial_answer": str(qa.get("adversarial_answer", "")),
                    "evidence": qa.get("evidence") or [],
                }
            )
    for cat in by_cat:
        rng.shuffle(by_cat[cat])

    per_cat = max(1, limit // len(CATEGORY_NAMES))
    chosen = []
    for cat in sorted(CATEGORY_NAMES):
        chosen.extend(by_cat[cat][:per_cat])
    # Top up if rounding left room
    if len(chosen) < limit:
        used = {x["uid"] for x in chosen}
        extras = [x for cat in sorted(CATEGORY_NAMES) for x in by_cat[cat] if x["uid"] not in used]
        rng.shuffle(extras)
        chosen.extend(extras[: limit - len(chosen)])
    chosen.sort(key=lambda x: (x["conv_idx"], x["category"], x["uid"]))
    return chosen[:limit]


def index_conversation(book: Notebook, conv_obj: dict) -> str:
    """Index a LoCoMo conversation into paired dialogue chunks and return full formatted haystack."""
    sessions = extract_sessions(conv_obj)
    haystack_parts = []
    turn_counter = 0
    for s_num, dt_str, turns in sessions:
        base_iso = parse_locomo_datetime(dt_str, s_num)
        base_ts = datetime.fromisoformat(base_iso.replace("Z", "+00:00")).timestamp()
        sess_lines = [f"### Session {s_num} [{dt_str}]"]
        i = 0
        while i < len(turns):
            chunk_turns = turns[i : i + 2]
            i += 2
            lines = []
            for t in chunk_turns:
                spk = str(t.get("speaker") or "Speaker").strip()
                txt = str(t.get("text") or "").strip()
                blip = str(t.get("blip_caption") or "").strip()
                if blip:
                    txt = f"{txt} [shared photo: {blip}]".strip()
                if txt:
                    line = f"{spk}: {txt}"
                    lines.append(line)
                    sess_lines.append(line)
            if not lines:
                continue
            turn_counter += 1
            body = f"[{dt_str}]\n" + "\n".join(lines)
            at_iso = datetime.fromtimestamp(base_ts + turn_counter * 0.1, timezone.utc).isoformat().replace("+00:00", "Z")
            try:
                book.remember(
                    title=f"Session {s_num} ({dt_str})",
                    quote=body[:2400],
                    context=body[:2400],
                    source=f"s{s_num}#c{turn_counter}",
                    role="owner",
                    at=at_iso,
                )
            except Exception:
                pass
        haystack_parts.append("\n".join(sess_lines))
    return "\n\n".join(haystack_parts)


def chat_complete(
    base_url: str,
    model: str,
    messages: list[dict],
    *,
    max_tokens: int = 160,
    disable_thinking: bool = True,
) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t0 = time.perf_counter()
    with opener.open(req, timeout=180) as resp:
        data = json.load(resp)
    ms = (time.perf_counter() - t0) * 1000.0
    msg = data["choices"][0]["message"]
    content = (msg.get("content") or msg.get("reasoning_content") or "").strip()
    usage = data.get("usage") or {}
    return {
        "content": content,
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "latency_ms": round(ms, 1),
    }


def llm_judge_answer(
    base_url: str,
    model: str,
    question: str,
    gold: str,
    pred: str,
    cat_name: str,
    *,
    disable_thinking: bool = True,
) -> bool:
    if exact_substring_match(pred, gold):
        return True
    if not pred.strip() or any(pat in pred.lower() for pat in ABSTAIN_PATTERNS):
        return False
    prompt = (
        f"Category: {cat_name}\n"
        f"Question: {question}\n"
        f"Gold Reference Answer: {gold}\n"
        f"Model Answer: {pred}\n\n"
        "Is the Model Answer factually correct and consistent with the Gold Reference Answer? "
        "Allow equivalent date formats (e.g. '7 May 2023' vs 'May 7, 2023') and concise paraphrases, "
        "but reject wrong entities, wrong dates, hallucinations, or refusals. Reply ONLY YES or NO."
    )
    res = chat_complete(
        base_url,
        model,
        [
            {"role": "system", "content": "You are a strict factual QA evaluator. Reply ONLY YES or NO."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=8,
        disable_thinking=disable_thinking,
    )
    return res["content"].upper().startswith("YES")


def run_gb10_extract(args):
    from elephas.semantic import Semantic

    data_path = Path(args.data)
    data = json.loads(data_path.read_text(encoding="utf-8"))
    selected = sample_stratified_locomo(data, args.limit, args.seed)
    by_conv = defaultdict(list)
    for q in selected:
        by_conv[q["conv_idx"]].append(q)

    print(f"Loading Elephas Blackwell Semantic engine (NVFP4 + Reranker) for {len(selected)} LoCoMo questions...", flush=True)
    eng = Semantic()
    packs_out = {}
    index_timings = []

    for conv_idx in sorted(by_conv):
        qs = by_conv[conv_idx]
        with tempfile.TemporaryDirectory() as td:
            book = Notebook(Path(td) / f"locomo_{conv_idx}.sqlite")
            index_conversation(book, data[conv_idx]["conversation"])
            t0 = time.perf_counter()
            n_vec = eng.sync(book, batch_size=32)
            idx_s = round(time.perf_counter() - t0, 2)
            index_timings.append({"conv_idx": conv_idx, "notes": n_vec, "seconds": idx_s})
            print(f"  [conv {conv_idx}] indexed {n_vec} chunks on GB10 in {idx_s}s; querying {len(qs)} Qs...", flush=True)
            for q in qs:
                tq = time.perf_counter()
                pack = build_context_pack(
                    book,
                    q["question"],
                    scope="all",
                    engine=eng,
                    token_budget=args.token_budget,
                    max_items=args.max_items,
                    include_pinned=False,
                    allow_low_confidence=False,
                )
                q_ms = round((time.perf_counter() - tq) * 1000.0, 2)
                ordered = sorted(pack["evidence"], key=lambda x: x["at"])
                ctx = (
                    "MEMORY STATUS: ABSTAINED (no reliable matching memory found). "
                    "Reply concisely that this is not mentioned in the conversation history."
                    if pack["abstained"]
                    else "\n\n".join(f"[{h['title']}]\n{h['quote']}" for h in ordered)
                )
                packs_out[q["uid"]] = {
                    "abstained": pack["abstained"],
                    "confidence": pack["confidence"],
                    "evidence_count": len(ordered),
                    "retrieval_ms": q_ms,
                    "context": ctx,
                }

    payload = {
        "runtime": eng.runtime,
        "seed": args.seed,
        "limit": args.limit,
        "index_timings": index_timings,
        "packs": packs_out,
    }
    Path(args.gb10_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(packs_out)} GB10 NVFP4 LoCoMo packs to {args.gb10_out}", flush=True)


def run_eval(args):
    data_path = Path(args.data)
    if not data_path.is_file():
        urllib.request.urlretrieve(LOCOMO_URL, data_path)
    data = json.loads(data_path.read_text(encoding="utf-8"))
    selected = sample_stratified_locomo(data, args.limit, args.seed)
    gb10_data = json.loads(Path(args.gb10_packs).read_text(encoding="utf-8")) if args.gb10_packs else None
    gb10_packs = gb10_data["packs"] if gb10_data else {}

    regimes = ["full_haystack", "naive_top3_rag", "elephas_cpu"]
    if gb10_packs:
        regimes.append("elephas_gb10_nvfp4")

    by_conv = defaultdict(list)
    for q in selected:
        by_conv[q["conv_idx"]].append(q)

    stats = {
        r: {
            "correct": 0,
            "total": 0,
            "f1_scores": [],
            "exact_hits": 0,
            "non_adv_total": 0,
            "by_cat": defaultdict(lambda: {"correct": 0, "total": 0, "f1": [], "abstained_retr": 0}),
            "prompt_tokens": [],
            "llm_ms": [],
            "retrieval_ms": [],
        }
        for r in regimes
    }
    predictions = []
    done = 0

    system_prompt = (
        "Answer the question concisely in 1-2 sentences using ONLY the provided conversation history. "
        "Include specific dates, names, or facts when present. "
        "If the conversation history does not contain the answer or asks about something that never happened, "
        "reply explicitly: 'Not mentioned in the conversation history.'"
    )

    print(f"Evaluating {len(selected)} stratified LoCoMo questions across {regimes} on {args.model}...", flush=True)

    for conv_idx in sorted(by_conv):
        qs = by_conv[conv_idx]
        with tempfile.TemporaryDirectory() as td:
            book = Notebook(Path(td) / f"locomo_{conv_idx}.sqlite")
            full_haystack = index_conversation(book, data[conv_idx]["conversation"])

            for q in qs:
                done += 1
                question = q["question"]
                cat = q["category"]
                cat_name = q["category_name"]
                gold = q["answer"]
                decoy = q["adversarial_answer"]

                # 1. full_haystack
                ans_full = chat_complete(
                    args.base_url,
                    args.model,
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": f"Conversation History:\n{full_haystack}\n\nQuestion: {question}"},
                    ],
                    disable_thinking=args.disable_thinking,
                )

                # 2. naive_top3_rag
                t1 = time.perf_counter()
                naive_hits = book.search(question, scope="all", limit=3, allow_low_confidence=True)
                r_naive = round((time.perf_counter() - t1) * 1000.0, 2)
                naive_ctx = "\n\n".join(f"[{h['title']}]\n{h['quote']}" for h in naive_hits) or "(none)"
                ans_naive = chat_complete(
                    args.base_url,
                    args.model,
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": f"Retrieved Notes:\n{naive_ctx}\n\nQuestion: {question}"},
                    ],
                    disable_thinking=args.disable_thinking,
                )

                # 3. elephas_cpu
                t2 = time.perf_counter()
                pack_cpu = build_context_pack(
                    book,
                    question,
                    scope="all",
                    token_budget=args.token_budget,
                    max_items=args.max_items,
                    include_pinned=False,
                    allow_low_confidence=True,
                )
                r_cpu = round((time.perf_counter() - t2) * 1000.0, 2)
                ordered_cpu = sorted(pack_cpu["evidence"], key=lambda x: x["at"])
                cpu_ctx = (
                    "MEMORY STATUS: ABSTAINED (no matching memory found)."
                    if pack_cpu["abstained"]
                    else "\n\n".join(f"[{h['title']}]\n{h['quote']}" for h in ordered_cpu)
                )
                ans_cpu = chat_complete(
                    args.base_url,
                    args.model,
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": f"Elephas Working Set ({len(ordered_cpu)} items):\n{cpu_ctx}\n\nQuestion: {question}"},
                    ],
                    disable_thinking=args.disable_thinking,
                )

                outputs = [
                    ("full_haystack", ans_full, 0.0, False),
                    ("naive_top3_rag", ans_naive, r_naive, len(naive_hits) == 0),
                    ("elephas_cpu", ans_cpu, r_cpu, pack_cpu["abstained"]),
                ]

                # 4. elephas_gb10_nvfp4 (if supplied)
                if gb10_packs and q["uid"] in gb10_packs:
                    gp = gb10_packs[q["uid"]]
                    ans_gb10 = chat_complete(
                        args.base_url,
                        args.model,
                        [
                            {"role": "system", "content": system_prompt},
                            {
                                "role": "user",
                                "content": f"Elephas Blackwell Working Set ({gp['evidence_count']} items):\n{gp['context']}\n\nQuestion: {question}",
                            },
                        ],
                        disable_thinking=args.disable_thinking,
                    )
                    outputs.append(("elephas_gb10_nvfp4", ans_gb10, gp["retrieval_ms"], gp["abstained"]))

                rec = {
                    "uid": q["uid"],
                    "category": cat,
                    "category_name": cat_name,
                    "question": question,
                    "gold": gold,
                    "adversarial_answer": decoy,
                    "regimes": {},
                }
                for rname, ans, rms, retr_abstained in outputs:
                    pred = ans["content"]
                    if cat == 5:
                        ok = grade_adversarial(pred, decoy)
                        f1 = 1.0 if ok else 0.0
                        ex = ok
                    else:
                        f1 = token_f1(pred, gold)
                        ex = exact_substring_match(pred, gold)
                        ok = llm_judge_answer(
                            args.base_url,
                            args.model,
                            question,
                            gold,
                            pred,
                            cat_name,
                            disable_thinking=args.disable_thinking,
                        )
                    st = stats[rname]
                    st["total"] += 1
                    st["correct"] += int(ok)
                    if cat != 5:
                        st["f1_scores"].append(f1)
                        st["exact_hits"] += int(ex)
                        st["non_adv_total"] += 1
                    st["by_cat"][cat_name]["total"] += 1
                    st["by_cat"][cat_name]["correct"] += int(ok)
                    st["by_cat"][cat_name]["f1"].append(f1)
                    st["by_cat"][cat_name]["abstained_retr"] += int(retr_abstained)
                    st["prompt_tokens"].append(ans["prompt_tokens"])
                    st["llm_ms"].append(ans["latency_ms"])
                    st["retrieval_ms"].append(rms)
                    rec["regimes"][rname] = {
                        "pred": pred,
                        "correct": ok,
                        "exact_match": ex,
                        "token_f1": f1,
                        "retr_abstained": retr_abstained,
                        "prompt_tokens": ans["prompt_tokens"],
                        "llm_ms": ans["latency_ms"],
                        "retrieval_ms": rms,
                    }
                predictions.append(rec)

                if done % 20 == 0 or done == len(selected):
                    line = " | ".join(f"{r}: {stats[r]['correct']}/{stats[r]['total']}" for r in regimes)
                    print(f"  [{done}/{len(selected)}] {line}", flush=True)

    summary = {}
    for r in regimes:
        st = stats[r]
        summary[r] = {
            "overall_acc": round(st["correct"] / max(1, st["total"]), 4),
            "correct": st["correct"],
            "total": st["total"],
            "qa_exact_match": round(st["exact_hits"] / max(1, st["non_adv_total"]), 4),
            "qa_mean_token_f1": round(statistics.mean(st["f1_scores"]), 4) if st["f1_scores"] else 0.0,
            "avg_prompt_tokens": round(statistics.mean(st["prompt_tokens"]), 1),
            "median_llm_ms": round(statistics.median(st["llm_ms"]), 1),
            "median_retrieval_ms": round(statistics.median(st["retrieval_ms"]), 2),
            "by_category": {
                cname: {
                    "correct": c["correct"],
                    "total": c["total"],
                    "acc": round(c["correct"] / max(1, c["total"]), 4),
                    "mean_f1": round(statistics.mean(c["f1"]), 4),
                    "retr_abstentions": c["abstained_retr"],
                }
                for cname, c in sorted(st["by_cat"].items())
            },
        }

    out_payload = {
        "benchmark": "LoCoMo (Snap Research, ACL 2024, locomo10.json)",
        "model": args.model,
        "seed": args.seed,
        "questions": len(selected),
        "gb10_runtime": gb10_data.get("runtime") if gb10_data else None,
        "summary": summary,
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.predictions_out:
        Path(args.predictions_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.predictions_out).write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["eval", "gb10-extract"], default="eval")
    p.add_argument("--data", default="/tmp/locomo10.json")
    p.add_argument("--base-url", default="http://127.0.0.1:18080/v1")
    p.add_argument("--model", default="qwen38-flash-next")
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--token-budget", type=int, default=2400)
    p.add_argument("--max-items", type=int, default=10)
    p.add_argument("--disable-thinking", action="store_true")
    p.add_argument("--gb10-out", default="/tmp/locomo_gb10_packs.json")
    p.add_argument("--gb10-packs", default="")
    p.add_argument("--out", default="docs/benchmarks/locomo-results.json")
    p.add_argument("--predictions-out", default="/tmp/locomo_predictions.json")
    args = p.parse_args()
    if args.mode == "gb10-extract":
        run_gb10_extract(args)
    else:
        run_eval(args)


if __name__ == "__main__":
    main()
