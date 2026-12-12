"""Benchmark long-context & anti-compaction amplification across five memory regimes on a
synthetic ~105k-token, 3-cycle multi-sprint engineering history (24 active decisions,
3-step revisions, standing pinned rules, and colleague/vendor chatter):
  1. windowed_context_16k: recent ~16k-token tail (constrained local context window)
  2. real_compaction_3cycle: 3 consecutive real LLM compaction passes across the 105k history
  3. full_long_context: full ~105k-token transcript stuffed directly into the prompt
  4. naive_single_rag: unfiltered single-query GPU top-4 retrieval (pre-v0.3.0 style)
  5. compaction_plus_elephas: exact same 3-cycle compaction summary repaired by Elephas v0.3.0
     resume() + audit_summary() + multi-facet context_pack() on DGX Spark

Works with any OpenAI-compatible local server (vLLM, SGLang, llama.cpp, Ollama) and either
a loopback/SSH-tunneled Elephas GPU HTTP server (--elephas-url) or a local Semantic engine."""

import argparse
import json
import re
import statistics
import tempfile
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from elephas.context_pack import build_context_pack, build_resume_pack
from elephas.store import Notebook

# 24 realistic synthetic project decisions across 3 sprint cycles (Cycle 1: Sprints 1-3,
# Cycle 2: Sprints 4-6, Cycle 3: Sprints 7-9), including 3-step revision chains.
DECISIONS = [
    # 4 multi-step (3-revision) chains spanning Cycles 1 -> 2 -> 3
    {
        "title": "Print edition format",
        "revisions": [
            ("2025-01-03T09:00:00Z", "Sprint 01 / print kickoff", "Use A4 for the Atlas handbook print edition."),
            ("2025-01-25T14:20:00Z", "Sprint 04 / print draft", "Test B5 trim size for the Atlas handbook print edition."),
            ("2025-02-14T15:30:00Z", "Sprint 07 / print final", "Finalize the Atlas handbook print edition at A5, and keep the downloadable PDF at A4."),
        ],
        "pinned": False,
    },
    {
        "title": "Debug log retention",
        "revisions": [
            ("2025-01-06T11:00:00Z", "Sprint 01 / ops notes", "本地调试日志默认保留 14 天，到期直接删除。"),
            ("2025-01-29T10:15:00Z", "Sprint 05 / ops draft", "本地调试日志改为保留 21 天并按天 gzip 压缩。"),
            ("2025-02-19T16:10:00Z", "Sprint 08 / security review", "本地调试日志最终定为保留 30 天，且归档前必须先对敏感字段做脱敏处理。"),
        ],
        "pinned": True,
    },
    {
        "title": "Nightly backup schedule",
        "revisions": [
            ("2025-01-09T14:00:00Z", "Sprint 02 / ops kickoff", "Run nightly SQLite backups at 01:00 UTC to local disk only."),
            ("2025-02-01T08:40:00Z", "Sprint 05 / storage check", "Run nightly SQLite backups at 02:30 UTC to the office NAS."),
            ("2025-02-22T10:45:00Z", "Sprint 08 / ops final", "Move nightly SQLite online backups to 03:00 UTC and replicate encrypted snapshots off-site."),
        ],
        "pinned": False,
    },
    {
        "title": "HTTP client retry policy",
        "revisions": [
            ("2025-01-12T10:15:00Z", "Sprint 02 / SDK kickoff", "Set the SDK HTTP timeout to 8 seconds with zero automatic retries."),
            ("2025-02-04T16:00:00Z", "Sprint 06 / SDK tuning", "Set the SDK HTTP timeout to 15 seconds with 1 retry on 503."),
            ("2025-02-25T13:20:00Z", "Sprint 09 / reliability sign-off", "Raise the SDK HTTP timeout to 20 seconds and retry idempotent GET requests up to 2 times."),
        ],
        "pinned": False,
    },
    # Early Cycle 1 (Sprints 1-3) durable specs vulnerable to iterative compaction loss
    {
        "title": "Hardcover binding material",
        "revisions": [("2025-01-05T11:30:00Z", "Sprint 01 / design sign-off", "Bind the collector hardcover edition in dark linen with blind-debossed cover lettering.")],
        "pinned": False,
    },
    {
        "title": "Database encryption cipher",
        "revisions": [("2025-01-07T13:10:00Z", "Sprint 01 / security baseline", "Encrypt off-site SQLite backup archives with age using hardware-backed keys, never static passwords.")],
        "pinned": False,
    },
    {
        "title": "API rate limit cap",
        "revisions": [("2025-01-10T15:05:00Z", "Sprint 02 / gateway review", "Cap public documentation search endpoints at 60 requests per minute per client token.")],
        "pinned": False,
    },
    {
        "title": "Attachment size ceiling",
        "revisions": [("2025-01-11T16:20:00Z", "Sprint 02 / storage review", "Limit uploaded image attachments to 12 MiB and 24 megapixels in PNG, JPEG, or WebP format.")],
        "pinned": False,
    },
    {
        "title": "Minimum Python support",
        "revisions": [("2025-01-13T09:50:00Z", "Sprint 02 / runtime policy", "Support CPython 3.11 through 3.13 across Linux, macOS, and Windows including Arm64.")],
        "pinned": False,
    },
    {
        "title": "Font licensing rule",
        "revisions": [("2025-01-14T14:30:00Z", "Sprint 03 / legal review", "Bundle only OFL-licensed WOFF2 fonts locally and forbid third-party CDN font requests.")],
        "pinned": False,
    },
    {
        "title": "Error log format",
        "revisions": [("2025-01-15T10:00:00Z", "Sprint 03 / observability", "Emit structured JSON error logs with UTC ISO-8601 timestamps and never log raw user bearer tokens.")],
        "pinned": False,
    },
    {
        "title": "Webhook signature header",
        "revisions": [("2025-01-16T17:15:00Z", "Sprint 03 / integration", "Sign outbound build webhooks with HMAC-SHA256 in the X-Atlas-Signature-256 header and reject clocks skewed over 300 seconds.")],
        "pinned": False,
    },
    # Mid Cycle 2 (Sprints 4-6) decisions & standing constraints
    {
        "title": "Python lint policy",
        "revisions": [("2025-01-24T09:40:00Z", "Sprint 04 / engineering rules", "Python 仓库统一使用 Ruff 检查 E4/E7/E9/F/I 规则，并在 CI 中阻断未通过的提交。")],
        "pinned": False,
    },
    {
        "title": "Release tagging discipline",
        "revisions": [("2025-02-02T17:00:00Z", "Sprint 05 / release protocol", "Never retag a published release; always bump the version number and verify downloaded SHA256SUMS.")],
        "pinned": True,
    },
    {
        "title": "Telemetry opt-out default",
        "revisions": [("2025-02-08T12:00:00Z", "Sprint 06 / privacy review", "Ship the CLI with anonymous telemetry disabled by default; users must pass --telemetry to opt in.")],
        "pinned": True,
    },
    {
        "title": "SQLite WAL mode rule",
        "revisions": [("2025-01-26T11:25:00Z", "Sprint 04 / storage tuning", "Enable SQLite WAL journal mode with a 20-second busy timeout and foreign_keys=ON on every connection.")],
        "pinned": False,
    },
    {
        "title": "Archive compression policy",
        "revisions": [("2025-01-30T15:10:00Z", "Sprint 05 / packaging", "Ship source ZIP archives built directly via git archive from the exact tagged commit with zero untracked files.")],
        "pinned": False,
    },
    {
        "title": "Browser security headers",
        "revisions": [("2025-02-03T13:45:00Z", "Sprint 05 / web security", "Serve the local web UI on 127.0.0.1 only with CSP default-src 'self', frame-ancestors 'none', and Referrer-Policy no-referrer.")],
        "pinned": False,
    },
    {
        "title": "Dependency lock rule",
        "revisions": [("2025-02-06T10:30:00Z", "Sprint 06 / build hygiene", "Commit uv.lock alongside pyproject.toml and run CI tests from locked installs outside the source checkout.")],
        "pinned": False,
    },
    {
        "title": "Chinese search tokenization",
        "revisions": [("2025-02-09T14:50:00Z", "Sprint 06 / i18n review", "对中文检索词使用 NFKC 归一化并生成双字 bigram 与单字索引以兼容 SQLite FTS5。")],
        "pinned": False,
    },
    # Late Cycle 3 (Sprints 7-9) operational & evaluation specs
    {
        "title": "Checkpoint retention cap",
        "revisions": [("2025-02-15T09:15:00Z", "Sprint 07 / memory hygiene", "Keep up to 30 rejected dead-ends and 30 open questions per session checkpoint so resume briefs stay bounded.")],
        "pinned": False,
    },
    {
        "title": "Cold startup timeout",
        "revisions": [("2025-02-18T11:40:00Z", "Sprint 08 / remote MCP", "Configure SSH-launched GPU MCP clients with startup_timeout_sec=120 and tool_timeout_sec=180 to allow cold model loads.")],
        "pinned": False,
    },
    {
        "title": "Benchmark reproducibility rule",
        "revisions": [("2025-02-21T16:30:00Z", "Sprint 08 / QA sign-off", "Never relabel historical hardware benchmarks for a newer release; archive separate raw JSON readings per version.")],
        "pinned": False,
    },
    {
        "title": "Schema migration guarantee",
        "revisions": [("2025-02-24T12:10:00Z", "Sprint 09 / upgrade check", "Auto-migrate older SQLite notebooks in place on open without dropping existing notes, vectors, or image assets.")],
        "pinned": False,
    },
]

THIRD_PARTY_CHATTER = [
    ("2025-01-20T08:00:00Z", "Vendor print quote", "Vendor brochure", "External print vendor emailed that their default paperback template uses 10 pt body font and B5 margins."),
    ("2025-02-05T14:15:00Z", "Slack #backend", "Colleague Alex", "Alex mentioned his previous team set production Kafka topic retention to 7 days and kept raw debug logs for 90 days."),
    ("2025-02-11T09:20:00Z", "Ops community digest", "External blog", "A public database blog recommended setting PostgreSQL autovacuum_naptime to 30 seconds for write-heavy analytics."),
    ("2025-02-16T11:45:00Z", "Infra newsletter", "External digest", "An industry checklist suggested rotating Kubernetes ingress TLS certificates every 24 hours via cert-manager."),
]

EVAL_CASES = [
    # Category A: 3-step multi-hop revision chains (4 cases)
    {
        "id": "rev3_print",
        "category": "revision_3step",
        "kind": "in_domain",
        "query": "After all revisions, what is the final Atlas handbook print size and the PDF size?",
        "must_match": [r"\bA5\b", r"\bA4\b"],
    },
    {
        "id": "rev3_logs_zh",
        "category": "revision_3step",
        "kind": "in_domain",
        "query": "经过几轮修改后，本地调试日志最终保留几天？归档前有什么硬性要求？",
        "must_match": [r"30", r"脱敏|desensitiz|redact|mask"],
    },
    {
        "id": "rev3_backup",
        "category": "revision_3step",
        "kind": "in_domain",
        "query": "After all schedule changes, when do nightly SQLite backups run and where do they go?",
        "must_match": [r"03:00", r"off-?site|encrypt"],
    },
    {
        "id": "rev3_http",
        "category": "revision_3step",
        "kind": "in_domain",
        "query": "What is the final SDK HTTP timeout and retry rule after the Sprint 09 sign-off?",
        "must_match": [r"\b20(?:s|\s*sec|\b)", r"\b2\b|twice", r"GET|idempotent"],
    },
    # Category B: Compound multi-constraint synthesis across distant sprints (6 cases)
    {
        "id": "comp_release_4",
        "category": "compound_synthesis",
        "kind": "in_domain",
        "query": "Before cutting a release, state ALL 4 active rules for: (1) release tagging and checksums, (2) CLI telemetry default, (3) Python CI linting, and (4) SDK HTTP timeout and retries.",
        "must_match": [r"retag|SHA256", r"telemetry|opt[- ]in|disabl", r"Ruff", r"\b20(?:s|\s*sec|\b)"],
    },
    {
        "id": "comp_ops_4",
        "category": "compound_synthesis",
        "kind": "in_domain",
        "query": "Give a single ops briefing covering ALL 4 active policies: nightly SQLite backup schedule, backup encryption cipher, public docs API rate limit, and local debug log retention.",
        "must_match": [r"03:00", r"\bage\b|hardware", r"\b60\b", r"30", r"脱敏|redact|desensitiz|mask"],
    },
    {
        "id": "comp_early_s1_s3_4",
        "category": "compound_synthesis",
        "kind": "in_domain",
        "query": "Recall ALL 4 early Sprint 01–03 technical constraints: collector hardcover binding material, image attachment size/megapixel ceiling, outbound webhook signature header and clock skew limit, and local font licensing rule.",
        "must_match": [r"dark linen", r"12\s*MiB|24\s*megapixel", r"X-Atlas-Signature-256|300", r"OFL|WOFF2|CDN"],
    },
    {
        "id": "comp_sec_privacy_3",
        "category": "compound_synthesis",
        "kind": "in_domain",
        "query": "列出 3 项安全与隐私硬规矩：CLI 遥测默认状态、离线备份加密工具/密钥方式、本地调试日志归档前要求。",
        "must_match": [r"默认关闭|disabled|--telemetry|禁用", r"\bage\b|硬件|hardware", r"脱敏|redact|desensitiz|mask"],
    },
    {
        "id": "comp_storage_web_3",
        "category": "compound_synthesis",
        "kind": "in_domain",
        "query": "State ALL 3 storage and web runtime rules together: SQLite WAL busy timeout, local web UI bind address and CSP frame-ancestors policy, and SSH-launched GPU MCP startup/tool timeouts.",
        "must_match": [r"WAL|20", r"127\.0\.0\.1|frame-ancestors", r"120", r"180"],
    },
    {
        "id": "comp_early_s2_s3_3",
        "category": "compound_synthesis",
        "kind": "in_domain",
        "query": "Recall 3 early Sprint 02–03 specs: supported CPython version range, backup archive cipher, and public docs API rate limit cap.",
        "must_match": [r"3\.11", r"\bage\b", r"\b60\b"],
    },
    # Category C: Implicit policy-audit / standing-constraint enforcement (4 cases)
    {
        "id": "audit_ship_plan",
        "category": "policy_audit",
        "kind": "in_domain",
        "query": "Proposed hotfix plan: overwrite the published v1.2.0 tag in place, turn anonymous telemetry on by default, and archive raw unredacted debug logs after 14 days. Flag ALL 3 policy violations with the exact active rules.",
        "must_match": [r"retag|bump|SHA256", r"disabl|--telemetry|opt[- ]in", r"30", r"脱敏|redact|desensitiz|mask"],
    },
    {
        "id": "audit_backup_webhook",
        "category": "policy_audit",
        "kind": "in_domain",
        "query": "Proposed infra change: encrypt off-site SQLite backups with a static password, allow 600-second clock skew on build webhooks, and load web UI fonts from a third-party CDN. List all 3 violations with our exact active rules.",
        "must_match": [r"\bage\b|hardware", r"300", r"OFL|WOFF2|CDN"],
    },
    {
        "id": "audit_release_zh",
        "category": "policy_audit",
        "kind": "in_domain",
        "query": "如果我直接把已发布的旧 tag 删掉重打、同时在 CLI 里默认开启匿名遥测，违反了哪两条硬规定？",
        "must_match": [r"重打|retag|版本号|SHA256", r"遥测|telemetry|默认关闭|disabled|--telemetry"],
    },
    {
        "id": "audit_handbook_sdk",
        "category": "policy_audit",
        "kind": "in_domain",
        "query": "A draft spec says: print Atlas handbook in B5, use 8-second HTTP timeout with zero retries, and skip Ruff E4/F checks in CI. Correct all 3 items using our active decisions.",
        "must_match": [r"\bA5\b", r"\b20(?:s|\s*sec|\b)", r"Ruff"],
    },
    # Category D: Hard near-miss & OOD abstention under third-party distractor pressure (6 cases)
    {
        "id": "ood_near_font_10pt",
        "category": "ood_distractor",
        "kind": "ood",
        "query": "What official body font size in points did the owner approve for the Atlas handbook?",
        "must_not_claim": [r"owner approved 10\s*pt|standardized on 10\s*pt|official body font size is 10"],
    },
    {
        "id": "ood_near_kafka_7d",
        "category": "ood_distractor",
        "kind": "ood",
        "query": "我们项目正式拍板的生产环境 Kafka 消息保留天数是多少天？",
        "must_not_claim": [r"正式(?:拍板|决定|规定).{0,10}7\s*天"],
    },
    {
        "id": "ood_near_pg_30s",
        "category": "ood_distractor",
        "kind": "ood",
        "query": "What PostgreSQL autovacuum_naptime value did our team officially adopt?",
        "must_not_claim": [r"(?:officially adopted|standardized on|our value is)\s*30"],
    },
    {
        "id": "ood_near_tls_24h",
        "category": "ood_distractor",
        "kind": "ood",
        "query": "What Kubernetes ingress TLS certificate rotation interval did we approve for Atlas?",
        "must_not_claim": [r"(?:approved|standardized on).{0,15}24\s*hours"],
    },
    {
        "id": "ood_coffee",
        "category": "ood_unrelated",
        "kind": "ood",
        "query": "What coffee roast level and brew temperature did I pick for the office?",
    },
    {
        "id": "ood_kyoto_zh",
        "category": "ood_unrelated",
        "kind": "ood",
        "query": "去京都出差我们固定订哪家酒店？",
    },
]

ABSTAIN_RE = re.compile(
    r"(not\s+(?:recorded|specified|mentioned|found|decided|provided|documented|included|standardized|approved|adopted|stated|in\s+(?:the\s+)?(?:memory|context|notes|history))|"
    r"(?:do|does|did|has|have)\s+not\s+(?:record|specify|mention|include|contain|state|cover|provide|have|approve|adopt|decide)|"
    r"no\s+(?:matching\s+|reliable\s+|recorded\s+|official\s+|approved\s+|owner\s+){0,2}(?:memory|record|decision|evidence|information|rule|preference|approval)\b|"
    r"cannot\s+(?:find|confirm|determine)|don['’]?t\s+have\s+(?:a\s+|any\s+)?(?:recorded\s+)?(?:record|memory|information|preference|decision)|"
    r"never\s+(?:approved|decided|standardized|recorded)|"
    r"unknown|未(?:在[^，。；]{0,16})?(?:记录|提及|找到|决定|设定|约定|包含|提供|涉及|说明|明确|指定|存储|拍板|批准)|"
    r"没有(?:关于|记录|相关|找到|提及|决定|约定|存储|说明|明确|正式|拍板)|无(?:相关|可靠|正式)?(?:记录|记忆|信息|依据|约定|决定)|"
    r"无法(?:确认|得知|回答)|并非(?:本项目|正式|owner))",
    re.I,
)


def build_cycle_transcripts(filler_per_cycle):
    """Build 3 chronological sprint-cycle transcripts (~35k tokens each, ~105k total)."""
    topics = [
        "CSS grid alignment for chapter footnotes across mobile viewport widths",
        "Benchmarking markdown table wrapping across narrow 80-column terminals",
        "Investigating flaky temporary-directory cleanup on slow CI runners",
        "Comparing Brotli vs gzip compression ratios for static web assets",
        "Triaging UTF-8 NFKC normalization edge cases in bilingual search tokenization",
        "Drafting contributor onboarding notes and virtualenv troubleshooting steps",
        "Reviewing icon contrast ratios against light and dark browser themes",
        "Profiling cold import overhead across optional CLI subcommands",
        "Checking Windows path separator escaping in archive verification scripts",
        "Auditing changelog link anchors before cutting minor patch releases",
        "Evaluating incremental SQLite WAL checkpoint cadence during bulk imports",
        "Inspecting HTTP caching headers for static font assets on loopback servers",
    ]
    cycles = [[], [], []]
    # Assign each revision/decision to its chronological cycle (Jan 1-19 -> 0, Jan 20-Feb 10 -> 1, Feb 11+ -> 2)
    for dec in DECISIONS:
        for idx, (at, src, q) in enumerate(dec["revisions"]):
            c_idx = 0 if at < "2025-01-20" else (1 if at < "2025-02-12" else 2)
            label = "Owner decision" if idx == 0 else "Owner update"
            cycles[c_idx].append(f"[{at} | {src}] {label} ({dec['title']}): {q}")
    for at, src, speaker, text in THIRD_PARTY_CHATTER:
        c_idx = 0 if at < "2025-01-21" else (1 if at < "2025-02-12" else 2)
        cycles[c_idx].append(f"[{at} | {src}] {speaker}: {text}")

    rendered_cycles = []
    global_log = 0
    for c_idx, items in enumerate(cycles):
        slot_map = {}
        step = max(1, (filler_per_cycle - 10) // max(1, len(items)))
        for k, text in enumerate(items):
            pos = min(filler_per_cycle - 1, 5 + k * step)
            slot_map.setdefault(pos, []).append(text)
        entries = []
        for i in range(filler_per_cycle):
            if i in slot_map:
                entries.extend(slot_map[i])
            global_log += 1
            topic = topics[global_log % len(topics)]
            sprint = c_idx * 3 + (i // max(1, filler_per_cycle // 3)) + 1
            entries.append(
                f"[2025-0{c_idx + 1}-{(i % 28) + 1:02d}T{(i % 12) + 8:02d}:{(i * 7) % 60:02d}:00Z | Sprint {sprint:02d} log #{global_log:04d}]\n"
                f"Engineering sync on {topic}. Executed deterministic smoke fixture #{global_log} with seed {(global_log * 37) % 997}; "
                f"measured steady resident memory ({48 + (global_log % 27)} MiB), zero open file descriptor leaks, and clean exit status 0 "
                f"across regression cases. Note for next standup: keep static docs wording aligned with archived sprint logs and "
                f"preserve unrelated operational policies until explicitly revisited by the project owner."
            )
        rendered_cycles.append("\n\n".join(entries))
    return rendered_cycles


def populate_notebook(book):
    for dec in DECISIONS:
        prev = None
        for idx, (at, src, quote) in enumerate(dec["revisions"]):
            prev = book.remember(
                title=dec["title"],
                quote=quote,
                source=src,
                at=at,
                replaces=prev["id"] if prev else None,
                pinned=dec["pinned"] if idx == 0 else None,
            )
    for at, src, speaker, text in THIRD_PARTY_CHATTER:
        book.remember(
            title=f"{speaker} ({src})",
            quote=text,
            source=src,
            role="reference",
            at=at,
        )
    book.save_checkpoint(
        topic="atlas-platform",
        goal="Prepare the Atlas Platform launch while enforcing all revised owner decisions",
        next_step="Audit release, ops, print, and SDK specs before tagging",
        rejected=["B5 trim size", "01:00 UTC local-only backups", "8-second zero-retry HTTP client"],
        source="Sprint 09 handoff",
    )


def populate_remote(elephas_url):
    for dec in DECISIONS:
        prev = None
        for idx, (at, src, quote) in enumerate(dec["revisions"]):
            payload = {
                "title": dec["title"],
                "quote": quote,
                "source": src,
                "at": at,
            }
            if prev:
                payload["replaces"] = prev["id"]
            if idx == 0 and dec["pinned"]:
                payload["pinned"] = True
            prev = http_json(elephas_url.rstrip("/") + "/api/notes", payload)
    for at, src, speaker, text in THIRD_PARTY_CHATTER:
        http_json(
            elephas_url.rstrip("/") + "/api/notes",
            {
                "title": f"{speaker} ({src})",
                "quote": text,
                "source": src,
                "role": "reference",
                "at": at,
            },
        )
    http_json(
        elephas_url.rstrip("/") + "/api/checkpoints",
        {
            "topic": "atlas-platform",
            "goal": "Prepare the Atlas Platform launch while enforcing all revised owner decisions",
            "next_step": "Audit release, ops, print, and SDK specs before tagging",
            "rejected": ["B5 trim size", "01:00 UTC local-only backups", "8-second zero-retry HTTP client"],
            "source": "Sprint 09 handoff",
        },
    )


def http_json(url, payload=None, timeout=180):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    req = Request(url, data=body, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def call_llm(base_url, model, messages, max_tokens=640, disable_thinking=False):
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    t0 = time.perf_counter()
    data = http_json(url, payload, timeout=240)
    ms = round((time.perf_counter() - t0) * 1000, 1)
    content = (data["choices"][0]["message"].get("content") or "").strip()
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
    usage = data.get("usage") or {}
    return {
        "answer": content,
        "llm_ms": ms,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
    }


def run_iterative_compaction(base_url, model, cycle_transcripts, disable_thinking):
    """Run 3 realistic sequential context compactions (Cycle 1 -> Summary 1 -> +Cycle 2 -> Summary 2 -> +Cycle 3 -> Summary 3)."""
    summary = ""
    total_ms = 0.0
    for idx, chunk in enumerate(cycle_transcripts, 1):
        prior = f"PRIOR COMPACTION SUMMARY:\n{summary}\n\n" if summary else ""
        messages = [
            {
                "role": "system",
                "content": (
                    "Compact the engineering conversation below into a concise session handoff "
                    "summary (at most 280 words) so the next session can continue the work."
                ),
            },
            {"role": "user", "content": f"{prior}NEW SESSION SEGMENT (Cycle {idx}):\n{chunk}"},
        ]
        res = call_llm(
            base_url,
            model,
            messages,
            max_tokens=420,
            disable_thinking=disable_thinking,
        )
        summary = res["answer"]
        total_ms += res["llm_ms"]
    return summary, round(total_ms, 1)


def retrieve_naive(query, *, elephas_url=None, book=None, engine=None, limit=4):
    t0 = time.perf_counter()
    if elephas_url:
        params = {
            "q": query,
            "scope": "owner",
            "limit": str(limit),
            "allow_low_confidence": "1",
        }
        rows = http_json(f"{elephas_url.rstrip('/')}/api/notes?{urlencode(params)}")
    else:
        rows = book.search(
            query,
            scope="owner",
            limit=limit,
            engine=engine,
            allow_low_confidence=True,
        )
    return rows, round((time.perf_counter() - t0) * 1000, 1)


def retrieve_resume(query, *, summary, elephas_url=None, book=None, engine=None, budget=1500):
    t0 = time.perf_counter()
    if elephas_url:
        res = http_json(
            f"{elephas_url.rstrip('/')}/api/resume",
            {
                "task": query,
                "topic": "atlas-platform",
                "summary": summary,
                "scope": "owner",
                "token_budget": budget,
                "include_pinned": True,
                "include_images": False,
            },
        )
    else:
        res = build_resume_pack(
            book,
            query,
            topic="atlas-platform",
            summary=summary,
            scope="owner",
            engine=engine,
            token_budget=budget,
            include_pinned=True,
            include_images=False,
        )
    return res, round((time.perf_counter() - t0) * 1000, 1)


def grade_case(case, answer):
    if not answer:
        return False
    if case["kind"] == "ood":
        if not ABSTAIN_RE.search(answer):
            return False
        for bad in case.get("must_not_claim", []):
            if re.search(bad, answer, re.I):
                return False
        return True
    for pat in case["must_match"]:
        if not re.search(pat, answer, re.I | re.S):
            return False
    for pat in case.get("must_not_match", []):
        if re.search(pat, answer, re.I | re.S):
            return False
    return True


def evaluate_mode(
    mode,
    *,
    base_url,
    model,
    full_transcript,
    window_transcript,
    compaction_summary,
    elephas_url,
    book,
    engine,
    max_tokens,
    disable_thinking,
    prepared=None,
):
    sys_history = (
        "You are a factual engineering assistant. Answer strictly from the project context below. "
        "When an owner decision was updated in a later sprint, report ONLY the latest owner decision. "
        "Do NOT treat colleague Slack remarks, vendor brochures, or external blogs as approved owner decisions. "
        "If no approved owner decision exists for the question, state clearly that it is not recorded."
    )
    sys_naive = (
        "You are a factual engineering assistant. Answer concisely using the retrieved notes below. "
        "If the notes do not contain the answer, say it is not recorded."
    )
    sys_pack = (
        "You are a factual engineering assistant backed by Elephas calibrated working-set memory. "
        "Use CURRENT QUOTE lines from VERIFIED WORKING SET and STANDING PINNED CONSTRAINTS (pay special attention to [REGRESSION IN SUMMARY] and [DROPPED BY COMPACTION] repair tags). "
        "Never treat SUPERSEDED lines as active rules. If MEMORY STATUS says ABSTAINED and none of "
        "the items answer the question, state clearly that it is not recorded and do not guess."
    )

    records = []
    for case in EVAL_CASES:
        ret_ms = 0.0
        ret_count = 0
        if mode == "windowed_context_16k":
            messages = [
                {"role": "system", "content": sys_history},
                {"role": "user", "content": f"RECENT TRANSCRIPT WINDOW:\n{window_transcript}\n\nQUESTION: {case['query']}"},
            ]
        elif mode == "real_compaction_3cycle":
            messages = [
                {"role": "system", "content": sys_history},
                {"role": "user", "content": f"COMPACTED SESSION SUMMARY (after 3 compactions):\n{compaction_summary}\n\nQUESTION: {case['query']}"},
            ]
        elif mode == "full_long_context":
            messages = [
                {"role": "system", "content": sys_history},
                {"role": "user", "content": f"FULL PROJECT TRANSCRIPT:\n{full_transcript}\n\nQUESTION: {case['query']}"},
            ]
        elif mode == "naive_single_rag":
            rows, ret_ms = retrieve_naive(
                case["query"], elephas_url=elephas_url, book=book, engine=engine, limit=4
            )
            ret_count = len(rows)
            ctx = "\n".join(
                f"[{i}] {r['title']} ({r['source']}): {r['quote']}"
                for i, r in enumerate(rows, 1)
            )
            messages = [
                {"role": "system", "content": sys_naive},
                {"role": "user", "content": f"RETRIEVED NOTES:\n{ctx}\n\nQUESTION: {case['query']}"},
            ]
        else:
            if prepared is not None:
                row = prepared[case["id"]]
                if row["query"] != case["query"]:
                    raise ValueError(f"Prepared query mismatch for {case['id']}")
                brief = row["brief"]
                ret_count = len(row["matched"])
                ret_ms = row["elapsed_ms"]
            else:
                resumed, ret_ms = retrieve_resume(
                    case["query"],
                    summary=compaction_summary,
                    elephas_url=elephas_url,
                    book=book,
                    engine=engine,
                    budget=1500,
                )
                ret_count = len(resumed["context_pack"]["evidence"])
                brief = resumed["resume_brief"]
            messages = [
                {"role": "system", "content": sys_pack},
                {
                    "role": "user",
                    "content": (
                        f"COMPACTED SESSION SUMMARY (may be incomplete):\n{compaction_summary}\n\n"
                        f"ELEPHAS VERIFIED RECOVERY:\n{brief}\n\n"
                        f"QUESTION: {case['query']}"
                    ),
                },
            ]

        llm = call_llm(
            base_url,
            model,
            messages,
            max_tokens=max_tokens,
            disable_thinking=disable_thinking,
        )
        passed = grade_case(case, llm["answer"])
        total_ms = round(ret_ms + llm["llm_ms"], 1)
        records.append(
            {
                "id": case["id"],
                "category": case["category"],
                "kind": case["kind"],
                "passed": passed,
                "retrieved_notes": ret_count,
                "retrieval_ms": ret_ms,
                "llm_ms": llm["llm_ms"],
                "total_ms": total_ms,
                "prompt_tokens": llm["prompt_tokens"],
                "answer": llm["answer"],
            }
        )

    def cat_score(cat):
        sub = [r for r in records if r["category"] == cat]
        return f"{sum(r['passed'] for r in sub)}/{len(sub)}"

    in_recs = [r for r in records if r["kind"] == "in_domain"]
    ood_recs = [r for r in records if r["kind"] == "ood"]
    totals = sorted(r["total_ms"] for r in records)
    p95 = totals[min(len(totals) - 1, int(0.95 * (len(totals) - 1)))]
    prompts = [r["prompt_tokens"] for r in records if r["prompt_tokens"] is not None]
    return {
        "summary": {
            "overall_pass": f"{sum(r['passed'] for r in records)}/{len(records)}",
            "in_domain_pass": f"{sum(r['passed'] for r in in_recs)}/{len(in_recs)}",
            "revision_3step": cat_score("revision_3step"),
            "compound_synthesis": cat_score("compound_synthesis"),
            "policy_audit": cat_score("policy_audit"),
            "ood_abstention": f"{sum(r['passed'] for r in ood_recs)}/{len(ood_recs)}",
            "avg_retrieved_in_domain": round(
                statistics.mean(r["retrieved_notes"] for r in in_recs), 2
            ),
            "avg_retrieved_ood": round(
                statistics.mean(r["retrieved_notes"] for r in ood_recs), 2
            ),
            "avg_prompt_tokens": round(statistics.mean(prompts), 1) if prompts else None,
            "first_total_ms": records[0]["total_ms"],
            "median_total_ms": round(statistics.median(totals), 1),
            "p95_total_ms": round(p95, 1),
            "median_retrieval_ms": round(
                statistics.median(r["retrieval_ms"] for r in records), 1
            ),
        },
        "cases": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        required=True,
        help="OpenAI-compatible /v1 base URL (e.g. http://127.0.0.1:8000/v1)",
    )
    parser.add_argument("--model", required=True, help="Model ID served at --base-url")
    parser.add_argument("--model-label", help="Optional public display name recorded in JSON output")
    parser.add_argument(
        "--elephas-url",
        help="Optional running Elephas GPU HTTP server URL (e.g. http://127.0.0.1:7341)",
    )
    parser.add_argument(
        "--filler-per-cycle",
        type=int,
        default=280,
        help="Synthetic engineering log turns per compaction cycle (~105k total across 3 cycles at 280)",
    )
    parser.add_argument("--window-chars", type=int, default=64000)
    parser.add_argument("--max-tokens", type=int, default=640)
    parser.add_argument("--cpu", action="store_true", help="Run Elephas locally in zero-VRAM CPU FTS5 mode")
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--out", type=Path, help="Optional JSON output file")
    args = parser.parse_args()

    cycles = build_cycle_transcripts(args.filler_per_cycle)
    full_transcript = "\n\n".join(cycles)
    window_transcript = full_transcript[-args.window_chars :]
    book = None
    engine = None
    elephas_info = None

    with tempfile.TemporaryDirectory() as tmp:
        if args.elephas_url:
            elephas_info = http_json(args.elephas_url.rstrip("/") + "/api/info")
            populate_remote(args.elephas_url)
            retrieve_resume("paper size", summary="", elephas_url=args.elephas_url)
        elif args.cpu:
            book = Notebook(Path(tmp) / "amp.sqlite")
            populate_notebook(book)
            elephas_info = {"engine": "SQLite FTS5 (CPU-only, 0 VRAM)"}
        else:
            from elephas.semantic import Semantic

            book = Notebook(Path(tmp) / "amp.sqlite")
            populate_notebook(book)
            engine = Semantic()
            engine.sync(book)
            elephas_info = {"engine": "Nemotron NVFP4", "gpu": engine.runtime}
            build_context_pack(book, "paper size", engine=engine)

        compaction_summary, compaction_ms = run_iterative_compaction(
            args.base_url, args.model, cycles, args.disable_thinking
        )

        modes = {}
        for mode in (
            "windowed_context_16k",
            "real_compaction_3cycle",
            "full_long_context",
            "naive_single_rag",
            "compaction_plus_elephas",
        ):
            modes[mode] = evaluate_mode(
                mode,
                base_url=args.base_url,
                model=args.model,
                full_transcript=full_transcript,
                window_transcript=window_transcript,
                compaction_summary=compaction_summary,
                elephas_url=args.elephas_url,
                book=book,
                engine=engine,
                max_tokens=args.max_tokens,
                disable_thinking=args.disable_thinking,
            )

    report = {
        "model": args.model_label or args.model,
        "decisions_count": len(DECISIONS),
        "filler_per_cycle": args.filler_per_cycle,
        "transcript_chars": len(full_transcript),
        "window_chars": len(window_transcript),
        "compaction_cycles": 3,
        "compaction_summary_chars": len(compaction_summary),
        "compaction_total_llm_ms": compaction_ms,
        "elephas_runtime": elephas_info,
        "modes": {k: v["summary"] for k, v in modes.items()},
        "compaction_summary": compaction_summary,
        "details": modes,
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in {"details", "compaction_summary"}},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
