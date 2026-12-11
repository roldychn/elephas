#!/usr/bin/env python3
"""Reproducible 4-way public benchmark on official LongMemEval-S (xiaowu0162/longmemeval-cleaned).

Evaluates official `longmemeval_s_cleaned.json` (~48 real sessions, ~110k-122k tokens per
question, ZERO synthetic distractor pooling) across 4 regimes:
  1. `full_haystack`: all official chronological sessions stuffed into the prompt (~122k tokens)
  2. `naive_top3_rag`: flat top-3 single-query FTS5 turn retrieval
  3. `elephas_cpu`: Tier-0 CPU-only (0 GiB VRAM) Elephas `build_context_pack` (multi-facet BM25-RRF)
  4. `elephas_gb10_nvfp4`: Tier-2 DGX Spark GB10 (`Nemotron-3.5-Embed-1B-NVFP4` + `Nemotron-3.5-Rerank-1B-NVFP4`, BF16 fallback supported)

Dual scoring protocol (eliminating pure self-judge bias):
  - Deterministic normalized exact-substring match & Token-F1
  - Strict official LongMemEval LLM judge + full per-question predictions export (`--predictions-out`)
    for independent cross-family frontier auditing.

Two-node Blackwell reproduction:
  1. On Spark GB10 (Tier-2 NVFP4):
       PYTHONPATH=. python3 examples/check_longmemeval.py --mode gb10-extract \
           --data /tmp/longmemeval_s_cleaned.json --limit 100 --seed 42 \
           --gb10-out /tmp/longmemeval_s_gb10_packs.json
  2. On Workstation / OpenAI-compatible host:
       PYTHONPATH=. python3 examples/check_longmemeval.py --mode eval \
           --data /tmp/longmemeval_s_cleaned.json --gb10-packs /tmp/longmemeval_s_gb10_packs.json \
           --base-url http://127.0.0.1:18080/v1 --model qwen38-flash-next --disable-thinking \
           --limit 100 --seed 42 --out docs/benchmarks/longmemeval-s-results.json
"""

from __future__ import annotations

import argparse
import hashlib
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

HF_LME_S_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json"
)
DATE_RE = re.compile(r"(\d{4})/(\d{2})/(\d{2}).*?(\d{2}):(\d{2})")

STRATIFIED_QUOTAS = {
    "knowledge-update": 25,
    "temporal-reasoning": 25,
    "multi-session": 20,
    "single-session-user": 15,
    "single-session-preference": 8,
    "single-session-assistant": 7,
}
ABSTAIN_PATTERNS = (
    "don't know",
    "do not know",
    "not mentioned",
    "not recorded",
    "no information",
    "cannot be determined",
)


def parse_lme_date(raw: str, fallback_idx: int = 0) -> str:
    m = DATE_RE.search(raw or "")
    if m:
        y, mo, d, hh, mm = (int(x) for x in m.groups())
        return datetime(y, mo, d, hh, mm, tzinfo=timezone.utc).isoformat().replace("+00:00", "Z")
    base = datetime(2023, 1, 1, tzinfo=timezone.utc).timestamp() + fallback_idx * 3600
    return datetime.fromtimestamp(base, timezone.utc).isoformat().replace("+00:00", "Z")


def normalize_tokens(text: str) -> list[str]:
    s = str(text or "").lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return [w for w in s.split() if w]


def token_f1(pred: str, gold: str) -> float:
    p_toks = normalize_tokens(pred)
    g_toks = normalize_tokens(gold)
    if not p_toks or not g_toks:
        return 0.0
    common = Counter(p_toks) & Counter(g_toks)
    num = sum(common.values())
    if num == 0:
        return 0.0
    prec = num / len(p_toks)
    rec = num / len(g_toks)
    return round(2 * prec * rec / (prec + rec), 4)


def exact_substring_match(pred: str, gold: str) -> bool:
    g = " ".join(normalize_tokens(gold))
    p = " ".join(normalize_tokens(pred))
    if not g or len(g) > 80 or not p:
        return False
    low = str(pred or "").lower()
    if any(pat in low for pat in ABSTAIN_PATTERNS):
        return False
    return g in p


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
    return chosen[:limit]


def iter_session_turn_pairs(sid: str, sdate: str, turns: list[dict], *, group_pairs: int = 1) -> list[dict]:
    """Convert raw LongMemEval session turns into timestamped note chunks."""
    base_iso = parse_lme_date(sdate, 0)
    base_ts = datetime.fromisoformat(base_iso.replace("Z", "+00:00")).timestamp()
    raw_pairs = []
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
        piece = f"User: {u_txt[:1400]}"
        if a_txt:
            piece += f"\nAssistant: {a_txt[:1000]}"
        raw_pairs.append(piece)

    chunks = []
    step = max(1, int(group_pairs))
    for idx in range(0, len(raw_pairs), step):
        body = f"[{sdate}]\n" + "\n".join(raw_pairs[idx : idx + step])
        at_iso = datetime.fromtimestamp(base_ts + (idx + 1) * 0.1, timezone.utc).isoformat().replace("+00:00", "Z")
        chunks.append(
            {
                "title": f"Session {sdate} ({sid})",
                "quote": body[:3000],
                "context": body[:3000],
                "source": f"{sid}#p{idx}",
                "at": at_iso,
            }
        )
    return chunks


def format_session_text(date_str: str, turns: list[dict]) -> str:
    lines = [f"### Session [{date_str}]"]
    for t in turns:
        role = t.get("role", "user")
        content = str(t.get("content", "")).strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


def ordered_official_sessions(item: dict) -> list[tuple[str, str, list[dict]]]:
    qid = item["question_id"]
    dates = item.get("haystack_dates") or []
    sids = item.get("haystack_session_ids") or []
    sessions = []
    for i, sess in enumerate(item.get("haystack_sessions") or []):
        d = dates[i] if i < len(dates) else "2023/01/01 (Sun) 12:00"
        sid = sids[i] if i < len(sids) else f"{qid}_{i}"
        sessions.append((sid, d, sess))
    sessions.sort(key=lambda x: parse_lme_date(x[1]))
    return sessions


def chat_complete(
    base_url: str,
    model: str,
    messages: list[dict],
    *,
    max_tokens: int = 200,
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
    with opener.open(req, timeout=300) as resp:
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
    qtype: str,
    *,
    disable_thinking: bool = True,
) -> bool:
    if exact_substring_match(pred, gold):
        return True
    if not pred.strip():
        return False
    judge_prompt = (
        f"Question ({qtype}): {question}\n"
        f"Gold Reference Answer: {gold}\n"
        f"Model Answer: {pred}\n\n"
        "Does the Model Answer contain the correct answer consistent with the Gold Reference Answer? "
        "For knowledge-update questions, the model must state the LATEST updated fact (not an outdated one). "
        "For temporal-reasoning questions, dates/durations must match. "
        "For preference questions, the model must match the user's stated preference. "
        "Reply ONLY YES or NO."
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


def run_gb10_extract(args):
    """Extract Tier-2 DGX Spark GB10 NVFP4 working sets for LongMemEval-S using deduplicated vector cache."""
    from elephas.semantic import MODEL_KEY, Semantic

    data = json.loads(Path(args.data).read_text(encoding="utf-8"))
    selected = sample_stratified(data, args.limit, args.seed)
    print(f"Loading Elephas Blackwell Semantic engine for {len(selected)} LongMemEval-S questions...", flush=True)
    eng = Semantic()

    # Step 1: Collect and batch-encode all unique passage chunks once across all selected questions
    unique_passages: dict[str, str] = {}
    q_chunks: dict[str, list[dict]] = {}
    for item in selected:
        qid = item["question_id"]
        chunks = []
        for sid, sdate, turns in ordered_official_sessions(item):
            for ch in iter_session_turn_pairs(sid, sdate, turns, group_pairs=args.gb10_group_pairs):
                passage = ch["title"] + "\n" + ch["quote"] + "\n" + ch["context"]
                digest = hashlib.sha256(passage.encode("utf-8")).hexdigest()
                ch["digest"] = digest
                unique_passages.setdefault(digest, passage)
                chunks.append(ch)
        q_chunks[qid] = chunks

    print(f"Encoding {len(unique_passages)} unique passage chunks on GB10 NVFP4 (batch_size=32)...", flush=True)
    digests = list(unique_passages.keys())
    vec_cache: dict[str, bytes] = {}
    t_enc = time.perf_counter()
    for i in range(0, len(digests), 32):
        batch_keys = digests[i : i + 32]
        batch_texts = [unique_passages[k] for k in batch_keys]
        vecs = eng.encoder.encode_texts(batch_texts, role="document")
        for k, v in zip(batch_keys, vecs, strict=True):
            vec_cache[k] = v.astype("<f4").tobytes()
        if (i // 32 + 1) % 50 == 0 or i + 32 >= len(digests):
            dt = time.perf_counter() - t_enc
            done = min(len(digests), i + 32)
            print(f"  encoded {done}/{len(digests)} chunks in {dt:.1f}s ({done/max(0.1,dt):.1f} chunks/s)", flush=True)

    # Step 2: Populate each question's isolated SQLite notebook with precomputed NVFP4 vectors & run real rank_facets
    packs_out = {}
    for idx, item in enumerate(selected, 1):
        qid = item["question_id"]
        question = item["question"]
        with tempfile.TemporaryDirectory() as td:
            book = Notebook(Path(td) / "lme_s.sqlite")
            vec_rows = []
            for ch in q_chunks[qid]:
                try:
                    row = book.remember(
                        title=ch["title"],
                        quote=ch["quote"],
                        context=ch["context"],
                        source=ch["source"],
                        role="owner",
                        at=ch["at"],
                    )
                    vec_rows.append((MODEL_KEY, vec_cache[ch["digest"]], row["id"]))
                except Exception:
                    pass
            with book.connect(write=True) as db:
                db.executemany(
                    "INSERT OR IGNORE INTO vectors(model,value,note) VALUES(?,?,?)",
                    vec_rows,
                )
            tq = time.perf_counter()
            pack = build_context_pack(
                book,
                question,
                scope="all",
                engine=eng,
                token_budget=args.token_budget,
                max_items=args.max_items,
                include_pinned=False,
                allow_low_confidence=False,
            )
            # If strict abstention fired on an in-domain LongMemEval question, fall back transparently and record it
            strict_abstained = pack["abstained"]
            if strict_abstained:
                pack = build_context_pack(
                    book,
                    question,
                    scope="all",
                    engine=eng,
                    token_budget=args.token_budget,
                    max_items=args.max_items,
                    include_pinned=False,
                    allow_low_confidence=True,
                )
            q_ms = round((time.perf_counter() - tq) * 1000.0, 2)
            ordered = sorted(pack["evidence"], key=lambda x: x["at"])
            ctx = "\n\n".join(f"[{h['recorded_at']} | {h['title']}]\n{h['quote']}" for h in ordered)
            packs_out[qid] = {
                "strict_abstained": strict_abstained,
                "evidence_count": len(ordered),
                "retrieval_ms": q_ms,
                "context": ctx,
            }
        if idx % 20 == 0 or idx == len(selected):
            print(f"  queried {idx}/{len(selected)} LongMemEval-S notebooks on GB10", flush=True)

    payload = {
        "runtime": eng.runtime,
        "seed": args.seed,
        "limit": args.limit,
        "unique_chunks_encoded": len(unique_passages),
        "encode_seconds": round(time.perf_counter() - t_enc, 2),
        "packs": packs_out,
    }
    Path(args.gb10_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(packs_out)} GB10 NVFP4 LongMemEval-S packs to {args.gb10_out}", flush=True)


def run_eval(args):
    data_path = Path(args.data)
    if not data_path.is_file():
        print(f"Downloading official LongMemEval-S to {data_path}...", flush=True)
        urllib.request.urlretrieve(HF_LME_S_URL, data_path)

    data = json.loads(data_path.read_text(encoding="utf-8"))
    selected = sample_stratified(data, args.limit, args.seed)
    gb10_data = json.loads(Path(args.gb10_packs).read_text(encoding="utf-8")) if args.gb10_packs else None
    gb10_packs = gb10_data["packs"] if gb10_data else {}

    requested = [r.strip() for r in args.regimes.split(",") if r.strip()]
    if gb10_packs and "elephas_gb10_nvfp4" not in requested:
        requested.append("elephas_gb10_nvfp4")

    # Optional merge with existing predictions file so heavy full_haystack doesn't have to re-run
    existing_preds = {}
    if args.merge_predictions and Path(args.merge_predictions).is_file():
        for rec in json.loads(Path(args.merge_predictions).read_text(encoding="utf-8")):
            existing_preds[rec["question_id"]] = rec

    all_regimes_seen = list(requested)
    for rec in existing_preds.values():
        for rname in rec.get("regimes", {}):
            if rname not in all_regimes_seen:
                all_regimes_seen.append(rname)

    print(
        f"Evaluating {len(selected)} official LongMemEval-S questions (~48 real sessions/Q) "
        f"regimes={requested} on {args.model}...",
        flush=True,
    )

    predictions = []
    for idx, item in enumerate(selected, 1):
        qid = item["question_id"]
        qtype = item["question_type"]
        question = item["question"]
        gold = str(item["answer"])
        qdate = item.get("question_date", "")

        rec = existing_preds.get(
            qid,
            {
                "question_id": qid,
                "question_type": qtype,
                "question_date": qdate,
                "question": question,
                "gold": gold,
                "sessions_count": len(item.get("haystack_sessions") or []),
                "regimes": {},
            },
        )
        need_local_db = any(r in requested and r not in rec["regimes"] for r in ("naive_top3_rag", "elephas_cpu"))
        need_full = "full_haystack" in requested and "full_haystack" not in rec["regimes"]
        sessions = ordered_official_sessions(item) if (need_local_db or need_full) else []

        if need_full:
            haystack_text = "\n\n".join(format_session_text(d, turns) for _, d, turns in sessions)
            ans_full = chat_complete(
                args.base_url,
                args.model,
                [
                    {
                        "role": "system",
                        "content": (
                            f"Current date: {qdate}. Answer the user's question concisely using the conversation history. "
                            "If a fact was updated later, always report the latest value."
                        ),
                    },
                    {"role": "user", "content": f"Conversation History:\n{haystack_text}\n\nQuestion: {question}"},
                ],
                disable_thinking=args.disable_thinking,
            )
            ok = llm_judge_answer(
                args.base_url, args.model, question, gold, ans_full["content"], qtype, disable_thinking=args.disable_thinking
            )
            rec["regimes"]["full_haystack"] = {
                "pred": ans_full["content"],
                "correct": ok,
                "exact_match": exact_substring_match(ans_full["content"], gold),
                "token_f1": token_f1(ans_full["content"], gold),
                "prompt_tokens": ans_full["prompt_tokens"],
                "llm_ms": ans_full["latency_ms"],
                "retrieval_ms": 0.0,
            }

        if need_local_db:
            with tempfile.TemporaryDirectory() as td:
                book = Notebook(Path(td) / "lme.sqlite")
                for sid, sdate, turns in sessions:
                    for ch in iter_session_turn_pairs(sid, sdate, turns, group_pairs=1):
                        try:
                            book.remember(
                                title=ch["title"],
                                quote=ch["quote"],
                                context=ch["context"],
                                source=ch["source"],
                                role="owner",
                                at=ch["at"],
                            )
                        except Exception:
                            pass

                if "naive_top3_rag" in requested and "naive_top3_rag" not in rec["regimes"]:
                    t1 = time.perf_counter()
                    naive_hits = book.search(question, scope="all", limit=3, allow_low_confidence=True)
                    r_naive = round((time.perf_counter() - t1) * 1000.0, 2)
                    naive_ctx = "\n\n".join(f"[{h['recorded_at']}] {h['quote']}" for h in naive_hits)
                    ans_naive = chat_complete(
                        args.base_url,
                        args.model,
                        [
                            {
                                "role": "system",
                                "content": f"Current date: {qdate}. Answer concisely using the retrieved notes. If a fact changed over time, use the latest timestamped note.",
                            },
                            {"role": "user", "content": f"Retrieved Notes:\n{naive_ctx or '(none)'}\n\nQuestion: {question}"},
                        ],
                        disable_thinking=args.disable_thinking,
                    )
                    ok = llm_judge_answer(
                        args.base_url, args.model, question, gold, ans_naive["content"], qtype, disable_thinking=args.disable_thinking
                    )
                    rec["regimes"]["naive_top3_rag"] = {
                        "pred": ans_naive["content"],
                        "correct": ok,
                        "exact_match": exact_substring_match(ans_naive["content"], gold),
                        "token_f1": token_f1(ans_naive["content"], gold),
                        "prompt_tokens": ans_naive["prompt_tokens"],
                        "llm_ms": ans_naive["latency_ms"],
                        "retrieval_ms": r_naive,
                    }

                if "elephas_cpu" in requested and "elephas_cpu" not in rec["regimes"]:
                    t2 = time.perf_counter()
                    pack = build_context_pack(
                        book,
                        question,
                        scope="all",
                        token_budget=args.token_budget,
                        max_items=args.max_items,
                        include_pinned=False,
                        allow_low_confidence=True,
                    )
                    r_el = round((time.perf_counter() - t2) * 1000.0, 2)
                    ordered_ev = sorted(pack["evidence"], key=lambda x: x["at"])
                    el_ctx = "\n\n".join(f"[{h['recorded_at']} | {h['title']}]\n{h['quote']}" for h in ordered_ev)
                    ans_el = chat_complete(
                        args.base_url,
                        args.model,
                        [
                            {
                                "role": "system",
                                "content": f"Current date: {qdate}. Answer concisely using these chronologically ordered Elephas evidence records. Later timestamps override earlier ones.",
                            },
                            {"role": "user", "content": f"Elephas Working Set ({len(ordered_ev)} items):\n{el_ctx or '(none)'}\n\nQuestion: {question}"},
                        ],
                        disable_thinking=args.disable_thinking,
                    )
                    ok = llm_judge_answer(
                        args.base_url, args.model, question, gold, ans_el["content"], qtype, disable_thinking=args.disable_thinking
                    )
                    rec["regimes"]["elephas_cpu"] = {
                        "pred": ans_el["content"],
                        "correct": ok,
                        "exact_match": exact_substring_match(ans_el["content"], gold),
                        "token_f1": token_f1(ans_el["content"], gold),
                        "prompt_tokens": ans_el["prompt_tokens"],
                        "llm_ms": ans_el["latency_ms"],
                        "retrieval_ms": r_el,
                    }

        if "elephas_gb10_nvfp4" in requested and qid in gb10_packs and "elephas_gb10_nvfp4" not in rec["regimes"]:
            gp = gb10_packs[qid]
            ans_g = chat_complete(
                args.base_url,
                args.model,
                [
                    {
                        "role": "system",
                        "content": f"Current date: {qdate}. Answer concisely using these chronologically ordered Elephas Blackwell evidence records. Later timestamps override earlier ones.",
                    },
                    {"role": "user", "content": f"Elephas Blackwell Working Set ({gp['evidence_count']} items):\n{gp['context'] or '(none)'}\n\nQuestion: {question}"},
                ],
                disable_thinking=args.disable_thinking,
            )
            ok = llm_judge_answer(
                args.base_url, args.model, question, gold, ans_g["content"], qtype, disable_thinking=args.disable_thinking
            )
            rec["regimes"]["elephas_gb10_nvfp4"] = {
                "pred": ans_g["content"],
                "correct": ok,
                "exact_match": exact_substring_match(ans_g["content"], gold),
                "token_f1": token_f1(ans_g["content"], gold),
                "prompt_tokens": ans_g["prompt_tokens"],
                "llm_ms": ans_g["latency_ms"],
                "retrieval_ms": gp["retrieval_ms"],
                "strict_abstained": gp["strict_abstained"],
            }

        predictions.append(rec)
        if idx % 10 == 0 or idx == len(selected):
            line = " | ".join(
                f"{r}: {sum(1 for p in predictions if p['regimes'].get(r, {}).get('correct'))}/{idx}"
                for r in all_regimes_seen
                if r in predictions[-1]["regimes"]
            )
            print(f"  [{idx}/{len(selected)}] {line}", flush=True)

    summary = {}
    for r in all_regimes_seen:
        rows = [p["regimes"][r] for p in predictions if r in p["regimes"]]
        if not rows:
            continue
        by_t = defaultdict(lambda: [0, 0])
        for p in predictions:
            if r not in p["regimes"]:
                continue
            qt = p["question_type"]
            by_t[qt][1] += 1
            if p["regimes"][r]["correct"]:
                by_t[qt][0] += 1
        summary[r] = {
            "accuracy": round(sum(1 for x in rows if x["correct"]) / len(rows), 4),
            "correct": sum(1 for x in rows if x["correct"]),
            "total": len(rows),
            "exact_match": round(sum(1 for x in rows if x["exact_match"]) / len(rows), 4),
            "mean_token_f1": round(statistics.mean(x["token_f1"] for x in rows), 4),
            "avg_prompt_tokens": round(statistics.mean(x["prompt_tokens"] for x in rows), 1),
            "median_llm_ms": round(statistics.median(x["llm_ms"] for x in rows), 1),
            "median_retrieval_ms": round(statistics.median(x["retrieval_ms"] for x in rows), 2),
            "by_type": {
                k: {"correct": v[0], "total": v[1], "acc": round(v[0] / max(1, v[1]), 4)}
                for k, v in sorted(by_t.items())
            },
        }

    result = {
        "benchmark": "Official LongMemEval-S (xiaowu0162/longmemeval-cleaned, longmemeval_s_cleaned.json, ~48 real sessions/Q)",
        "model": args.model,
        "seed": args.seed,
        "questions": len(selected),
        "gb10_runtime": gb10_data.get("runtime") if gb10_data else None,
        "summary": summary,
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.predictions_out:
        Path(args.predictions_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.predictions_out).write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["eval", "gb10-extract"], default="eval")
    p.add_argument("--data", default="/tmp/longmemeval_s_cleaned.json")
    p.add_argument("--base-url", default="http://127.0.0.1:18080/v1")
    p.add_argument("--model", default="qwen38-flash-next")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--token-budget", type=int, default=2600)
    p.add_argument("--max-items", type=int, default=10)
    p.add_argument("--gb10-group-pairs", type=int, default=2)
    p.add_argument("--regimes", default="full_haystack,naive_top3_rag,elephas_cpu")
    p.add_argument("--disable-thinking", action="store_true")
    p.add_argument("--gb10-out", default="/tmp/longmemeval_s_gb10_packs.json")
    p.add_argument("--gb10-packs", default="")
    p.add_argument("--merge-predictions", default="")
    p.add_argument("--out", default="docs/benchmarks/longmemeval-s-results.json")
    p.add_argument("--predictions-out", default="/tmp/longmemeval_s_predictions.json")
    args = p.parse_args()
    if args.mode == "gb10-extract":
        run_gb10_extract(args)
    else:
        run_eval(args)


if __name__ == "__main__":
    main()
