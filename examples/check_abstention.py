"""Benchmark Elephas GPU retrieval: calibrated OOD abstention, trailing-noise pruning,
single-note reranking, and multimodal image abstention on a synthetic bilingual notebook."""

import argparse
import json
import statistics
import tempfile
import time
from importlib.resources import files
from pathlib import Path

from elephas.semantic import Semantic
from elephas.store import Notebook


def populate(book, repo_root):
    a = book.remember(
        title="Print format",
        quote="Use A4 for the print edition.",
        source="Print review / turn 1",
        at="2025-01-01T10:00:00Z",
    )
    book.remember(
        title="Print format",
        quote="Use A5 for print. Keep the PDF at A4.",
        source="Print review / turn 3",
        replaces=a["id"],
        at="2025-01-02T10:00:00Z",
    )
    book.remember(
        title="Cover material",
        quote="Bind the hardcover edition in dark linen.",
        source="Design review / turn 2",
        at="2025-01-03T10:00:00Z",
    )
    book.remember(
        title="API timeout",
        quote="Keep the HTTP client timeout at 20 seconds and retry idempotent GET requests twice.",
        source="Backend review / turn 4",
        at="2025-01-04T10:00:00Z",
    )
    book.remember(
        title="Database backup",
        quote="Run nightly SQLite online backups to encrypted off-site storage at 03:00 UTC.",
        source="Ops review / turn 1",
        at="2025-01-05T10:00:00Z",
    )
    log_old = book.remember(
        title="日志保留策略",
        quote="本地调试日志保留 14 天，超过后自动压缩归档。",
        source="运维会议 / 第 2 轮",
        at="2025-01-06T10:00:00Z",
    )
    book.remember(
        title="日志保留策略",
        quote="本地调试日志保留 30 天，但敏感字段必须先脱敏再归档。",
        source="运维会议 / 第 5 轮",
        replaces=log_old["id"],
        at="2025-01-07T10:00:00Z",
    )
    book.remember(
        title="代码格式化",
        quote="Python 项目统一使用 Ruff 检查 E4/E7/E9/F/I 规则，并在 CI 中强制执行。",
        source="工程规范 / 第 1 轮",
        at="2025-01-08T10:00:00Z",
    )
    book.remember(
        title="Release checklist",
        quote="Never retag a published release; always bump the version and verify downloaded SHA256SUMS.",
        source="Release review / turn 2",
        at="2025-01-09T10:00:00Z",
    )
    book.remember(
        title="Reference benchmark",
        quote="Draft vendor note quoted 45 ms latency on sample data.",
        source="Vendor PDF / p.4",
        role="reference",
        at="2025-01-10T10:00:00Z",
    )
    astronaut = files("elephas").joinpath("assets/astronaut.png").read_bytes()
    notebook_img = (repo_root / "docs/notebook.png").read_bytes()
    book.remember(
        title="Portrait",
        quote="Attachment 1",
        source="Public fixture",
        role="reference",
        image=astronaut,
        at="2025-01-11T10:00:00Z",
    )
    book.remember(
        title="Screenshot",
        quote="Attachment 2",
        source="Public fixture",
        role="reference",
        image=notebook_img,
        at="2025-01-12T10:00:00Z",
    )


IN_DOMAIN_TEXT = [
    ("What paper size did we choose for print?", "Print format", "Use A5 for print"),
    ("What material for the hardcover binding?", "Cover material", "dark linen"),
    ("HTTP client retry and timeout setting", "API timeout", "20 seconds"),
    ("When do SQLite backups run?", "Database backup", "03:00 UTC"),
    ("调试日志要保留多少天，有什么条件？", "日志保留策略", "30 天"),
    ("Python 代码检查工具和规则是什么？", "代码格式化", "Ruff"),
    ("Can we retag an already published release?", "Release checklist", "Never retag"),
    ("paper size", "Print format", "Keep the PDF at A4"),
    ("日志归档", "日志保留策略", "脱敏"),
]

OOD_TEXT = [
    "What coffee beans and roast level do I prefer?",
    "Which airline loyalty program should we use?",
    "Recommend a sourdough bread hydration percentage",
    "Kubernetes ingress TLS certificate renewal steps",
    "我最喜欢喝什么产地的手冲咖啡？",
    "周末去京都旅游的酒店预订偏好是什么？",
    "帮我查一下信用卡积分兑换里程规则",
    "How do I tune PostgreSQL autovacuum_naptime?",
    "What is the Wi-Fi password for the guest room?",
    "React server components hydration mismatch fix",
    "Favorite weekend cycling route",
    "今年冬天买哪款羽绒服比较好？",
]

IN_DOMAIN_IMAGES = [
    ("Portrait of a woman in an orange space suit", "Portrait"),
    ("穿橙色宇航服的女性肖像", "Portrait"),
    ("A screenshot of a notebook website with a search bar and navigation", "Screenshot"),
    ("带搜索栏的笔记网页截图", "Screenshot"),
]

OOD_IMAGES = [
    "A sleeping tabby cat on a wooden windowsill",
    "Espresso pouring into a ceramic cup",
    "Kubernetes ingress TLS certificate renewal steps",
    "我最喜欢喝什么产地的手冲咖啡？",
]


def run(repo_root):
    t_load = time.perf_counter()
    engine = Semantic()
    load_s = round(time.perf_counter() - t_load, 2)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        book = Notebook(tmp_dir / "abstain.sqlite")
        populate(book, repo_root)
        indexed = engine.sync(book)

        # Warm one query so CUDA kernels are initialized before timing.
        book.search("paper size", scope="owner", limit=8, engine=engine)

        in_cal_hits, in_uncal_hits = [], []
        in_top1_cal, in_top1_uncal = 0, 0
        in_ms = []
        in_details = []
        for query, expected_title, expected_substr in IN_DOMAIN_TEXT:
            t0 = time.perf_counter()
            cal = book.search(query, scope="owner", limit=8, engine=engine)
            ms = round((time.perf_counter() - t0) * 1000, 1)
            uncal = book.search(
                query,
                scope="owner",
                limit=8,
                engine=engine,
                allow_low_confidence=True,
            )
            in_ms.append(ms)
            in_cal_hits.append(len(cal))
            in_uncal_hits.append(len(uncal))
            ok_cal = bool(
                cal
                and cal[0]["title"] == expected_title
                and expected_substr in cal[0]["quote"]
            )
            ok_uncal = bool(
                uncal
                and uncal[0]["title"] == expected_title
                and expected_substr in uncal[0]["quote"]
            )
            in_top1_cal += int(ok_cal)
            in_top1_uncal += int(ok_uncal)
            in_details.append(
                {
                    "query": query,
                    "expected_title": expected_title,
                    "calibrated_top1_ok": ok_cal,
                    "calibrated_count": len(cal),
                    "uncalibrated_count": len(uncal),
                    "top1_logit": cal[0].get("rerank_logit") if cal else None,
                    "top1_relevance": cal[0].get("relevance") if cal else None,
                    "latency_ms": ms,
                }
            )

        ood_clean_cal, ood_fp_uncal = 0, 0
        ood_override_tagged = 0
        ood_ms = []
        ood_details = []
        for query in OOD_TEXT:
            t0 = time.perf_counter()
            cal = book.search(query, scope="owner", limit=8, engine=engine)
            ms = round((time.perf_counter() - t0) * 1000, 1)
            uncal = book.search(
                query,
                scope="owner",
                limit=8,
                engine=engine,
                allow_low_confidence=True,
            )
            ood_ms.append(ms)
            if not cal:
                ood_clean_cal += 1
            if uncal:
                ood_fp_uncal += 1
            if uncal and all("low_confidence_match" in r["cautions"] for r in uncal):
                ood_override_tagged += 1
            ood_details.append(
                {
                    "query": query,
                    "calibrated_abstained": len(cal) == 0,
                    "calibrated_count": len(cal),
                    "uncalibrated_count": len(uncal),
                    "top1_logit": uncal[0].get("rerank_logit") if uncal else None,
                    "latency_ms": ms,
                }
            )

        # Single-note sparse notebook check (verifies single candidate still runs reranker)
        sparse = Notebook(tmp_dir / "sparse.sqlite")
        sparse.remember(
            title="Only note",
            quote="Use A5 for the print edition.",
            source="Review / turn 1",
            at="2025-01-01T10:00:00Z",
        )
        engine.sync(sparse)
        sparse_in = sparse.search("print edition size", scope="owner", engine=engine)
        sparse_ood = sparse.search("favorite coffee beans", scope="owner", engine=engine)

        # Multimodal text->image in-domain vs OOD check
        img_in_ok = 0
        img_ood_clean = 0
        img_details = []
        for query, expected_title in IN_DOMAIN_IMAGES:
            hits = book.search(query, scope="images", limit=5, engine=engine)
            ok = bool(hits and hits[0]["title"] == expected_title)
            img_in_ok += int(ok)
            img_details.append(
                {
                    "kind": "in_domain",
                    "query": query,
                    "ok": ok,
                    "count": len(hits),
                    "top1_cosine": hits[0].get("cosine") if hits else None,
                }
            )
        for query in OOD_IMAGES:
            hits = book.search(query, scope="images", limit=5, engine=engine)
            abstained = len(hits) == 0
            img_ood_clean += int(abstained)
            img_details.append(
                {
                    "kind": "ood",
                    "query": query,
                    "abstained": abstained,
                    "count": len(hits),
                }
            )

        return {
            "runtime": engine.runtime,
            "load_seconds": load_s,
            "indexed_notes": indexed,
            "summary": {
                "in_domain_text_top1_calibrated": f"{in_top1_cal}/{len(IN_DOMAIN_TEXT)}",
                "in_domain_text_top1_uncalibrated": f"{in_top1_uncal}/{len(IN_DOMAIN_TEXT)}",
                "in_domain_avg_hits_calibrated": round(statistics.mean(in_cal_hits), 2),
                "in_domain_avg_hits_uncalibrated": round(
                    statistics.mean(in_uncal_hits), 2
                ),
                "ood_text_clean_abstentions_calibrated": f"{ood_clean_cal}/{len(OOD_TEXT)}",
                "ood_text_false_positives_uncalibrated": f"{ood_fp_uncal}/{len(OOD_TEXT)}",
                "ood_override_all_tagged": f"{ood_override_tagged}/{len(OOD_TEXT)}",
                "single_note_in_domain_hit": len(sparse_in) == 1,
                "single_note_ood_abstained": len(sparse_ood) == 0,
                "image_in_domain_top1": f"{img_in_ok}/{len(IN_DOMAIN_IMAGES)}",
                "image_ood_clean_abstentions": f"{img_ood_clean}/{len(OOD_IMAGES)}",
                "median_query_ms": round(statistics.median(in_ms + ood_ms), 1),
            },
            "in_domain_text": in_details,
            "ood_text": ood_details,
            "images": img_details,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="optional JSON output file")
    args = parser.parse_args()
    result = run(Path(__file__).resolve().parents[1])
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
