#!/usr/bin/env python3
"""Reproducible public benchmark on LongMemEval (xiaowu0162/longmemeval-cleaned).

Evaluates Elephas Tier-0 CPU-only (0 VRAM) `build_context_pack` vs:
  1. `full_haystack`: 20 chronologically ordered real LongMemEval sessions stuffed in prompt
  2. `naive_top3_rag`: flat top-3 lexical turn retrieval without multi-facet packing
  3. `elephas_cpu`: Elephas SQLite FTS5 `build_context_pack` (0 VRAM, timestamped sessions)

Dataset: downloads `longmemeval_oracle.json` (14.7 MB) from HuggingFace if not provided via --data,
and pools real distractor sessions from other LongMemEval items (deterministic seed) so every
question sits inside a realistic 20-session (~22k-35k token) multi-session haystack.

Example:
  PYTHONPATH=. python3 examples/check_longmemeval.py \
      --data /tmp/longmemeval_oracle.json \
      --base-url http://127.0.0.1:18080/v1 \
      --model qwen38-flash-next \
      --disable-thinking \
      --limit 60 \
      --out docs/longmemeval-results.json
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
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from elephas.context_pack import build_context_pack
from elephas.store import Notebook

HF_ORACLE_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json"
)
DATE_RE = re.compile(r"(\d{4})/(\d{2})/(\d{2}).*?(\d{2}):(\d{2})")

STRATIFIED_QUOTAS = {
    "knowledge-update": 15,
    "temporal-reasoning": 15,
    "multi-session": 10,
    "single-session-user": 10,
    "single-session-preference": 5,
    "single-session-assistant": 5,
}


def parse_lme_date(raw: str, fallback_idx: int = 0) -> str:
    m = DATE_RE.search(raw or "")
    if m:
        y, mo, d, hh, mm = (int(x) for x in m.groups())
        return datetime(y, mo, d, hh, mm, tzinfo=timezone.utc).isoformat().replace("+00:00", "Z")
    base = datetime(2023, 1, 1, tzinfo=timezone.utc).timestamp() + fallback_idx * 3600
    return datetime.fromtimestamp(base, timezone.utc).isoformat().replace("+00:00", "Z")


def chat_complete(base_url: str, model: str, messages: list[dict], *, max_tokens: int = 220, disable_thinking: bool = True) -> dict:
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


def judge_answer(base_url: str, model: str, question: str, gold: str, pred: str, qtype: str, *, disable_thinking: bool = True) -> bool:
    # Fast exact substring match for concise factual answers
    g_norm = re.sub(r"\s+", " ", str(gold).strip().lower())
    p_norm = re.sub(r"\s+", " ", str(pred).strip().lower())
    if g_norm and len(g_norm) <= 60 and g_norm in p_norm and "don't know" not in p_norm and "not mentioned" not in p_norm:
        return True
    if not p_norm:
        return False

    judge_prompt = (
        f"Question ({qtype}): {question}\n"
        f"Gold Reference Answer: {gold}\n"
        f"Model Answer: {pred}\n\n"
        "Does the Model Answer contain the correct answer consistent with the Gold Reference Answer? "
        "For knowledge-update questions, the model must state the LATEST updated fact (not an outdated one). "
        "For preference questions, the model must match the user's stated preference. "
        "Reply ONLY with YES or NO."
    )
    res = chat_complete(
        base_url,
        model,
        [
            {"role": "system", "content": "You are a strict LongMemEval evaluator. Reply ONLY YES or NO."},
            {"role": "user", "content": judge_prompt},
        ],
        max_tokens=8,
        disable_thinking=disable_thinking,
    )
    return res["content"].upper().startswith("YES")


def format_session_text(date_str: str, turns: list[dict]) -> str:
    lines = [f"### Session [{date_str}]"]
    for t in turns:
        role = t.get("role", "user")
        content = str(t.get("content", "")).strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


def sample_stratified(data: list[dict], limit: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    by_type = defaultdict(list)
    for item in data:
        by_type[item["question_type"]].append(item)
    for k in by_type:
        rng.shuffle(by_type[k])

    if limit >= len(data):
        return list(data)

    scale = limit / sum(STRATIFIED_QUOTAS.values())
    chosen = []
    for qtype, base_q in STRATIFIED_QUOTAS.items():
        take = max(1, round(base_q * scale))
        chosen.extend(by_type[qtype][:take])
    # Trim or pad deterministically to exact limit
    chosen = chosen[:limit]
    return chosen


def build_session_pool(data: list[dict]) -> list[tuple[str, str, str, list[dict]]]:
    pool = []
    for item in data:
        qid = item["question_id"]
        dates = item.get("haystack_dates") or []
        sids = item.get("haystack_session_ids") or []
        for idx, sess in enumerate(item.get("haystack_sessions") or []):
            d = dates[idx] if idx < len(dates) else "2023/01/01 (Sun) 12:00"
            sid = sids[idx] if idx < len(sids) else f"{qid}_{idx}"
            pool.append((qid, sid, d, sess))
    return pool


def run_benchmark(args):
    data_path = Path(args.data)
    if not data_path.is_file():
        print(f"Downloading LongMemEval oracle dataset to {data_path}...", flush=True)
        urllib.request.urlretrieve(HF_ORACLE_URL, data_path)

    data = json.loads(data_path.read_text(encoding="utf-8"))
    pool = build_session_pool(data)
    selected = sample_stratified(data, args.limit, args.seed)
    rng = random.Random(args.seed + 1)

    print(f"Evaluating {len(selected)} stratified LongMemEval questions (20 sessions/question) on {args.model}...", flush=True)

    regimes = ("full_haystack", "naive_top3_rag", "elephas_cpu")
    stats = {
        r: {
            "correct": 0,
            "total": 0,
            "by_type": defaultdict(lambda: [0, 0]),
            "prompt_tokens": [],
            "llm_ms": [],
            "retrieval_ms": [],
        }
        for r in regimes
    }

    for idx, item in enumerate(selected, 1):
        qid = item["question_id"]
        qtype = item["question_type"]
        question = item["question"]
        gold = str(item["answer"])
        qdate = item.get("question_date", "")

        # Assemble 20 real chronologically ordered sessions: question's own evidence + real distractors
        ev_sessions = []
        dates = item.get("haystack_dates") or []
        sids = item.get("haystack_session_ids") or []
        for i, sess in enumerate(item.get("haystack_sessions") or []):
            d = dates[i] if i < len(dates) else "2023/01/01 (Sun) 12:00"
            sid = sids[i] if i < len(sids) else f"{qid}_{i}"
            ev_sessions.append((sid, d, sess))

        need_distractors = max(0, args.sessions_per_question - len(ev_sessions))
        distractors = []
        while len(distractors) < need_distractors:
            cand = pool[rng.randrange(len(pool))]
            if cand[0] != qid:
                distractors.append((cand[1], cand[2], cand[3]))

        all_sessions = ev_sessions + distractors
        all_sessions.sort(key=lambda x: parse_lme_date(x[1]))

        # Index all 20 sessions into an isolated CPU-only Elephas SQLite notebook (0 VRAM)
        with tempfile.TemporaryDirectory() as td:
            book = Notebook(Path(td) / "lme.sqlite")
            turn_idx = 0
            for s_idx, (sid, sdate, turns) in enumerate(all_sessions):
                base_iso = parse_lme_date(sdate, s_idx)
                base_ts = datetime.fromisoformat(base_iso.replace("Z", "+00:00")).timestamp()
                # Store user+assistant turn pairs with exact session date in title & timestamp
                i = 0
                while i < len(turns):
                    t_u = turns[i]
                    u_txt = str(t_u.get("content", "")).strip()
                    a_txt = ""
                    if i + 1 < len(turns) and turns[i + 1].get("role") == "assistant":
                        a_txt = str(turns[i + 1].get("content", "")).strip()
                        i += 2
                    else:
                        i += 1
                    if not u_txt and not a_txt:
                        continue
                    turn_idx += 1
                    pair = f"[{sdate}] User: {u_txt[:1400]}"
                    if a_txt:
                        pair += f"\nAssistant: {a_txt[:1000]}"
                    at_iso = datetime.fromtimestamp(base_ts + turn_idx * 0.1, timezone.utc).isoformat().replace("+00:00", "Z")
                    try:
                        book.remember(
                            title=f"Session {sdate} ({sid})",
                            quote=pair[:3000],
                            context=pair[:3000],
                            source=f"{sid}#t{turn_idx}",
                            role="owner" if u_txt else "reference",
                            at=at_iso,
                        )
                    except Exception:
                        pass

            # 1. Regime: full_haystack (all 20 sessions chronological)
            haystack_text = "\n\n".join(format_session_text(d, turns) for _, d, turns in all_sessions)
            # Cap safety for extreme outliers while keeping realistic 25k-45k token prompts
            if len(haystack_text) > 160_000:
                haystack_text = haystack_text[-160_000:]
            ans_full = chat_complete(
                args.base_url,
                args.model,
                [
                    {"role": "system", "content": f"Current date: {qdate}. Answer the user's question concisely using the conversation history. If a fact was updated later, always report the latest value."},
                    {"role": "user", "content": f"Conversation History:\n{haystack_text}\n\nQuestion: {question}"},
                ],
                disable_thinking=args.disable_thinking,
            )

            # 2. Regime: naive_top3_rag (flat top-3 single-query lexical turns)
            t_r1 = time.perf_counter()
            naive_hits = book.search(question, scope="all", limit=3, allow_low_confidence=True)
            r_naive_ms = (time.perf_counter() - t_r1) * 1000.0
            naive_ctx = "\n\n".join(f"[{h['recorded_at']}] {h['quote']}" for h in naive_hits)
            ans_naive = chat_complete(
                args.base_url,
                args.model,
                [
                    {"role": "system", "content": f"Current date: {qdate}. Answer concisely using the retrieved notes. If a fact changed over time, use the latest timestamped note."},
                    {"role": "user", "content": f"Retrieved Notes:\n{naive_ctx or '(none)'}\n\nQuestion: {question}"},
                ],
                disable_thinking=args.disable_thinking,
            )

            # 3. Regime: elephas_cpu (Tier-0 CPU-only 0-VRAM multi-facet build_context_pack)
            t_r2 = time.perf_counter()
            pack = build_context_pack(
                book,
                question,
                scope="all",
                token_budget=2600,
                max_items=10,
                include_pinned=True,
                allow_low_confidence=True,
            )
            r_el_ms = (time.perf_counter() - t_r2) * 1000.0
            # Sort matched evidence chronologically so temporal-reasoning & knowledge-update order is explicit!
            ordered_ev = sorted(pack["evidence"], key=lambda x: x["at"])
            el_ctx = "\n\n".join(
                f"[{h['recorded_at']} | {h['title']}]\n{h['quote']}" for h in ordered_ev
            )
            ans_el = chat_complete(
                args.base_url,
                args.model,
                [
                    {"role": "system", "content": f"Current date: {qdate}. Answer concisely using these chronologically ordered Elephas evidence records. Later timestamps override earlier ones."},
                    {"role": "user", "content": f"Elephas Working Set ({len(ordered_ev)} items):\n{el_ctx or '(none)'}\n\nQuestion: {question}"},
                ],
                disable_thinking=args.disable_thinking,
            )

        for rname, ans, rms in (
            ("full_haystack", ans_full, 0.0),
            ("naive_top3_rag", ans_naive, r_naive_ms),
            ("elephas_cpu", ans_el, r_el_ms),
        ):
            ok = judge_answer(
                args.base_url, args.model, question, gold, ans["content"], qtype, disable_thinking=args.disable_thinking
            )
            st = stats[rname]
            st["total"] += 1
            if ok:
                st["correct"] += 1
            st["by_type"][qtype][1] += 1
            if ok:
                st["by_type"][qtype][0] += 1
            st["prompt_tokens"].append(ans["prompt_tokens"])
            st["llm_ms"].append(ans["latency_ms"])
            st["retrieval_ms"].append(round(rms, 2))

        if idx % 10 == 0 or idx == len(selected):
            print(
                f"  [{idx}/{len(selected)}] "
                + " | ".join(f"{r}: {stats[r]['correct']}/{stats[r]['total']}" for r in regimes),
                flush=True,
            )

    summary = {}
    for r in regimes:
        st = stats[r]
        summary[r] = {
            "accuracy": round(st["correct"] / max(1, st["total"]), 4),
            "correct": st["correct"],
            "total": st["total"],
            "avg_prompt_tokens": round(statistics.mean(st["prompt_tokens"]), 1),
            "median_llm_ms": round(statistics.median(st["llm_ms"]), 1),
            "avg_llm_ms": round(statistics.mean(st["llm_ms"]), 1),
            "median_retrieval_ms": round(statistics.median(st["retrieval_ms"]), 2),
            "by_type": {
                k: {"correct": v[0], "total": v[1], "acc": round(v[0] / max(1, v[1]), 4)}
                for k, v in sorted(st["by_type"].items())
            },
        }

    result = {
        "benchmark": "LongMemEval (xiaowu0162/longmemeval-cleaned, longmemeval_oracle.json + 20-session pooled real distractors)",
        "model": args.model,
        "seed": args.seed,
        "questions": len(selected),
        "sessions_per_question": args.sessions_per_question,
        "summary": summary,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="/tmp/longmemeval_oracle.json")
    p.add_argument("--base-url", default="http://127.0.0.1:18080/v1")
    p.add_argument("--model", default="qwen38-flash-next")
    p.add_argument("--limit", type=int, default=60)
    p.add_argument("--sessions-per-question", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--disable-thinking", action="store_true")
    p.add_argument("--out", default="docs/longmemeval-results.json")
    run_benchmark(p.parse_args())


if __name__ == "__main__":
    main()
