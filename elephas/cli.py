import argparse
import json
import os
import sys
from pathlib import Path

from .store import Notebook, iso


def home():
    return Path(
        os.environ.get("ELEPHAS_HOME", Path.home() / ".local" / "share" / "elephas")
    )


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="elephas",
        description="Keep decisions, source quotes and original images together.",
    )
    p.add_argument(
        "--db",
        type=Path,
        help="SQLite notebook path (demo uses a separate sample notebook)",
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    doctor = sub.add_parser(
        "doctor", help="identify the GPU runtime and test packed NVFP4"
    )
    doctor.add_argument(
        "--check", action="store_true", help="run a checkpoint-free FP4 projection"
    )
    doctor.add_argument("--json", action="store_true")
    for name in ("demo", "serve"):
        serve = sub.add_parser(
            name,
            help="open the sample notebook"
            if name == "demo"
            else "serve your notebook on loopback",
        )
        serve.add_argument("--port", type=int, default=7341)
        serve.add_argument("--gpu", action="store_true")
    for name in ("remember", "revise"):
        write = sub.add_parser(name)
        if name == "revise":
            write.add_argument("id")
        write.add_argument("--title", required=True)
        write.add_argument("--quote", required=True)
        write.add_argument("--source", required=True)
        write.add_argument(
            "--source-file",
            type=Path,
            help="store this UTF-8 context and check the quote is a literal substring",
        )
        write.add_argument("--role", choices=["owner", "reference"], default="owner")
        write.add_argument("--image", type=Path)
        write.add_argument("--at", help="ISO 8601 observation time with timezone")
        write.add_argument("--pin", action="store_true", help="mark as a standing constraint for context_pack")
    turn = sub.add_parser(
        "from-turn",
        help="import one verifiable user quote, with its original option question or image",
    )
    turn.add_argument("transcript", type=Path)
    turn.add_argument("--quote", required=True)
    turn.add_argument("--title", required=True)
    turn.add_argument("--source")
    turn.add_argument(
        "--attachment", type=int, help="one-based index of an embedded user image"
    )
    turn.add_argument("--replaces")
    recall = sub.add_parser(
        "recall", help="search the library or an explicitly selected Spark backend"
    )
    recall.add_argument("query", nargs="?", default="")
    recall.add_argument("--scope", choices=["all", "owner", "images"], default="all")
    recall.add_argument("--history", action="store_true")
    recall.add_argument("--as-of")
    recall.add_argument("--image", type=Path)
    recall.add_argument("--gpu", action="store_true")
    recall.add_argument("--spark", action="store_true")
    recall.add_argument("--allow-low-confidence", action="store_true")
    recall.add_argument("--limit", type=int, default=8)
    recall.add_argument("--json", action="store_true")
    pack = sub.add_parser(
        "pack",
        help="assemble a token-budgeted, revision-resolved working set for long-context tasks",
    )
    pack.add_argument("query")
    pack.add_argument("--scope", choices=["all", "owner"], default="owner")
    pack.add_argument("--as-of")
    pack.add_argument("--budget", type=int, default=1200)
    pack.add_argument("--limit", type=int, default=8)
    pack.add_argument("--no-pinned", action="store_true")
    pack.add_argument("--allow-low-confidence", action="store_true")
    pack.add_argument("--gpu", action="store_true")
    pack.add_argument("--json", action="store_true")
    ckpt = sub.add_parser(
        "checkpoint",
        help="save a structured pre-compaction state capsule (goal, next step, rejected paths)",
    )
    ckpt.add_argument("--topic", required=True)
    ckpt.add_argument("--goal", required=True)
    ckpt.add_argument("--next-step", default="")
    ckpt.add_argument("--rejected", action="append", default=[])
    ckpt.add_argument("--open-question", action="append", default=[])
    ckpt.add_argument("--source", default="")
    ckpt.add_argument("--json", action="store_true")
    res_cmd = sub.add_parser(
        "resume",
        help="recover verified working state after compaction and optionally audit a summary",
    )
    res_cmd.add_argument("task")
    res_cmd.add_argument("--topic")
    res_cmd.add_argument("--summary-file", type=Path)
    res_cmd.add_argument("--scope", choices=["all", "owner"], default="owner")
    res_cmd.add_argument("--budget", type=int, default=1500)
    res_cmd.add_argument("--no-pinned", action="store_true")
    res_cmd.add_argument("--allow-low-confidence", action="store_true")
    res_cmd.add_argument("--gpu", action="store_true")
    res_cmd.add_argument("--json", action="store_true")
    sub.add_parser("history").add_argument("id")
    export = sub.add_parser("original")
    export.add_argument("id")
    export.add_argument("file", type=Path)
    sub.add_parser("index", help="compute missing Nemotron embeddings")
    sub.add_parser(
        "forget-chain",
        help="erase an entire revision chain and its unreferenced assets",
    ).add_argument("id")
    hook = sub.add_parser(
        "hook",
        help="run Claude Code / agent lifecycle hooks (pre-compact, post-compact, post-tool)",
    )
    hook.add_argument("event", choices=["pre-compact", "post-compact", "post-tool"])
    hook.add_argument("--topic", help="explicit checkpoint/resume topic name")
    hook.add_argument("--budget", type=int, default=1400, help="token budget for post-compact brief")
    hook.add_argument("--threshold", type=int, default=4000, help="char threshold for post-tool obs:// spill")
    hook.add_argument("--scope", choices=["all", "owner"], default="all")
    sub.add_parser(
        "mcp", help="run agent tools over stdio (install the agent extra)"
    ).add_argument("--gpu", action="store_true")
    args = p.parse_args(argv)
    try:
        run(args)
    except (ValueError, KeyError, OSError, ImportError) as exc:
        p.exit(1, f"elephas: {exc}\n")


def run(a):
    if a.cmd == "doctor":
        from .doctor import doctor

        doctor(a.check, a.json)
        return
    if a.cmd == "recall" and a.spark:
        from .spark import retrieve

        if a.as_of or a.image or a.gpu or not a.query.strip():
            raise ValueError(
                "Spark accepts text queries with a scope; --as-of, --image and --gpu apply to a local notebook"
            )
        result = retrieve(
            os.getenv("ELEPHAS_SPARK_URL"),
            a.query,
            a.scope,
            a.limit,
            include_historical=a.history,
            allow_low_confidence=a.allow_low_confidence,
        )
        payload = result if a.json else result["chunks"]
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    book = Notebook(
        a.db or home() / ("demo.sqlite" if a.cmd == "demo" else "notebook.sqlite")
    )
    engine = None
    if getattr(a, "gpu", False) or a.cmd == "index":
        from .semantic import Semantic

        engine = Semantic()
    if a.cmd in {"serve", "demo"}:
        from .server import serve

        if a.cmd == "demo":
            from .demo import seed

            seed(book)
        serve(book, a.port, engine, demo=a.cmd == "demo")
    elif a.cmd in {"remember", "revise"}:
        row = book.remember(
            title=a.title,
            quote=a.quote,
            source=a.source,
            context=a.source_file.read_text(encoding="utf8") if a.source_file else None,
            image=a.image.read_bytes() if a.image else None,
            role=a.role,
            at=a.at,
            replaces=getattr(a, "id", None),
            pinned=True if a.pin else None,
        )
        print(row["id"])
    elif a.cmd == "recall":
        rows = book.search(
            a.query,
            scope=a.scope,
            history=a.history,
            as_of=a.as_of,
            limit=a.limit,
            picture=a.image.read_bytes() if a.image else None,
            engine=engine,
            allow_low_confidence=a.allow_low_confidence,
        )
        if a.json:
            print(json.dumps(rows, ensure_ascii=False, indent=2))
        else:
            for r in rows:
                tags = [r.get("status", "current")]
                if r.get("relevance"):
                    tags.append(f"rel={r['relevance']}")
                if r.get("rerank_logit") is not None:
                    tags.append(f"logit={r['rerank_logit']}")
                if r.get("cautions"):
                    tags.append("cautions=" + ",".join(r["cautions"]))
                meta = " · ".join(tags)
                print(
                    f"{r['id']}  {r['title']}  [{meta}]\n  {r['quote']}\n  {r['source']} · {r.get('recorded_at') or iso(r['at'])}"
                )
            if not rows:
                print("No matching evidence.")
    elif a.cmd == "pack":
        from .context_pack import build_context_pack

        packed = build_context_pack(
            book,
            a.query,
            scope=a.scope,
            as_of=a.as_of,
            engine=engine,
            token_budget=a.budget,
            max_items=a.limit,
            include_pinned=not a.no_pinned,
            allow_low_confidence=a.allow_low_confidence,
        )
        if a.json:
            print(json.dumps(packed, ensure_ascii=False, indent=2))
        else:
            print(packed["working_set"])
    elif a.cmd == "checkpoint":
        saved = book.save_checkpoint(
            topic=a.topic,
            goal=a.goal,
            next_step=a.next_step,
            rejected=a.rejected,
            open_questions=a.open_question,
            source=a.source,
        )
        print(json.dumps(saved, ensure_ascii=False, indent=2) if a.json else saved["id"])
    elif a.cmd == "resume":
        from .context_pack import build_resume_pack

        summary = a.summary_file.read_text(encoding="utf-8") if a.summary_file else None
        out = build_resume_pack(
            book,
            a.task,
            topic=a.topic,
            summary=summary,
            scope=a.scope,
            engine=engine,
            token_budget=a.budget,
            include_pinned=not a.no_pinned,
            allow_low_confidence=a.allow_low_confidence,
        )
        print(json.dumps(out, ensure_ascii=False, indent=2) if a.json else out["resume_brief"])
    elif a.cmd == "from-turn":
        from .turn import from_turn

        row = from_turn(
            book,
            a.transcript,
            title=a.title,
            quote=a.quote,
            source=a.source,
            attachment=a.attachment,
            replaces=a.replaces,
        )
        print(row["id"])
    elif a.cmd == "history":
        print(json.dumps(book.history(a.id), ensure_ascii=False, indent=2))
    elif a.cmd == "original":
        _, data = book.asset(a.id)
        with a.file.open("xb") as stream:
            stream.write(data)
    elif a.cmd == "index":
        print(f"Indexed {engine.sync(book)} memories")
    elif a.cmd == "forget-chain":
        book.forget(a.id)
    elif a.cmd == "hook":
        from .hooks import run_hook_cli

        stdin_text = "" if sys.stdin.isatty() else sys.stdin.read()
        out = run_hook_cli(
            book,
            a.event,
            stdin_text,
            topic=a.topic,
            budget=a.budget,
            threshold=a.threshold,
            scope=a.scope,
        )
        if out:
            print(out)
    elif a.cmd == "mcp":
        from .agent import start

        start(book, engine)


def main_mcp(argv=None):
    """Direct stdio MCP entry point for `uvx elephas-mcp`."""
    raw = list(sys.argv[1:] if argv is None else argv)
    known = {
        "doctor", "demo", "serve", "remember", "revise", "from-turn",
        "recall", "pack", "checkpoint", "resume", "history", "original",
        "index", "forget-chain", "hook", "mcp",
    }
    if raw and raw[0] in known:
        return main(raw)
    root_args = []
    mcp_args = []
    i = 0
    while i < len(raw):
        if raw[i] == "--db" and i + 1 < len(raw):
            root_args.extend([raw[i], raw[i + 1]])
            i += 2
        elif raw[i].startswith("--db="):
            root_args.append(raw[i])
            i += 1
        else:
            mcp_args.append(raw[i])
            i += 1
    return main([*root_args, "mcp", *mcp_args])


if __name__ == "__main__":
    main()
