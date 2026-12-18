import argparse
import json
import os
import sys
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from pathlib import Path

from .store import Notebook, iso


def _version() -> str:
    try:
        return pkg_version("elephas-mcp")
    except PackageNotFoundError:
        return "0.9.0"


def home():
    return Path(
        os.environ.get("ELEPHAS_HOME", Path.home() / ".local" / "share" / "elephas")
    )


def main(argv=None):
    from .guard import add_commands

    p = argparse.ArgumentParser(
        prog="elephas",
        description="Keep decisions, source quotes and original images together.",
    )
    p.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {_version()}",
    )
    p.add_argument(
        "--db",
        type=Path,
        help="SQLite notebook path (demo uses a separate sample notebook)",
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    for command, summary in (
        ("learn", "link a mistaken claim to an existing owner correction"),
        ("review", "review individual claims against current corrections without approving actions"),
    ):
        cmd = sub.add_parser(command, help=summary)
        cmd.add_argument("--file", type=Path, default=Path("-"), help="JSON object, default stdin")
    withdraw = sub.add_parser("unlearn", help="withdraw a derived cue, keeping the source receipt")
    withdraw.add_argument("receipt")
    sub.add_parser("replay", help="check each cue and test later corrections against earlier undisputed events")
    rescue = sub.add_parser("rescue", help="try a stale summary against a disposable local notebook")
    rescue.add_argument("--summary", help="test a different handoff summary")
    rescue.add_argument("--rule", help="replace the sample notebook with one invented rule (requires --summary)")
    rescue.add_argument("--budget", type=int, default=256)
    rescue.add_argument("--json", action="store_true")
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
    ckpt.add_argument("--receipt", action="append", default=[], help="local rule this task relies on (repeatable)")
    ckpt.add_argument("--spark-receipt", action="append", default=[], help="Spark owner receipt (repeatable)")
    ckpt.add_argument("--action-file", type=Path, help="non-secret JSON {tool, arguments}, use - for stdin")
    ckpt.add_argument("--json", action="store_true")
    guard = sub.add_parser("preflight", help="match the original plan, dependencies and proposed action")
    guard.add_argument("--topic", required=True)
    guard.add_argument("--checkpoint-id", required=True)
    guard.add_argument("--action-file", required=True, type=Path, help="JSON {tool, arguments}, use - for stdin")
    add_commands(sub)
    verify = sub.add_parser("verify", help="check explicit memory versions before acting (exit 2 for review)")
    verify.add_argument("receipts", nargs="+", help="receipt IDs or ev:// handles")
    verify.add_argument("--spark", action="store_true", help="check owner evidence on ELEPHAS_SPARK_URL")
    mode = verify.add_mutually_exclusive_group()
    mode.add_argument("--summary-file", type=Path, help="also audit a Spark handoff locally, use - for stdin")
    mode.add_argument("--choice-file", type=Path, help="compare exact Spark {question, answer} locally, use - for stdin")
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
    rev_cmd = sub.add_parser(
        "revert",
        help="non-destructively revert a head revision and restore its predecessor",
    )
    rev_cmd.add_argument("id")
    rev_cmd.add_argument("--reason", default="")
    rev_cmd.add_argument("--json", action="store_true")
    exp_cmd = sub.add_parser(
        "expand",
        help="losslessly expand a spilled obs://<id> handle (full, sliced, or query-focused)",
    )
    exp_cmd.add_argument("obs_id")
    exp_cmd.add_argument("--query", default="")
    exp_cmd.add_argument("--offset", type=int, default=0)
    exp_cmd.add_argument("--limit", type=int, default=4000)
    exp_cmd.add_argument("--json", action="store_true")
    con_cmd = sub.add_parser(
        "consolidate",
        help="CPU-only offline deduplication, conflict audit, and brief generation (dry-run by default)",
    )
    operations = con_cmd.add_mutually_exclusive_group()
    operations.add_argument("--rollback", type=Path, metavar="MANIFEST")
    con_cmd.add_argument("--manifest", type=Path, help="new rollback file for --apply")
    operations.add_argument("--apply", action="store_true", help="apply consolidation changes (default is dry-run)")
    con_cmd.add_argument("--json", action="store_true")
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
        help="run Claude Code / agent lifecycle hooks (pre-compact, post-compact, post-tool, doctor)",
    )
    hook.add_argument("event", choices=["pre-compact", "post-compact", "post-tool", "doctor"])
    hook.add_argument("--topic", help="explicit checkpoint/resume topic name")
    hook.add_argument("--budget", type=int, default=1400, help="token budget for post-compact brief")
    hook.add_argument("--threshold", type=int, default=4000, help="char threshold for post-tool obs:// spill")
    hook.add_argument("--scope", choices=["all", "owner"], default="owner")
    hook.add_argument("--settings", type=Path, help="explicit Claude Code settings.json path for doctor")
    hook.add_argument("--json", action="store_true", help="JSON output (for hook doctor)")
    inst = sub.add_parser(
        "install",
        help="safely install or uninstall Elephas hooks/MCP config for claude-code or codex",
    )
    inst.add_argument("target", choices=["claude-code", "codex"])
    inst.add_argument("--hooks", action="store_true", help="enable Codex lifecycle hooks (built in for Claude Code)")
    inst.add_argument("--archive-tools", action="store_true", help="opt in to local retention of large tool outputs")
    inst.add_argument("--db", type=Path, default=argparse.SUPPRESS)
    inst.add_argument("--project", type=Path, help="project directory (default: current directory)")
    inst.add_argument("--global", dest="global_scope", action="store_true", help="write to user home config (~/.claude)")
    inst.add_argument("--config", type=Path, help="explicit Codex config.toml path")
    inst.add_argument("--budget", type=int, default=1400)
    inst.add_argument("--threshold", type=int, default=4000)
    inst.add_argument("--guide", action="store_true", help="also manage fenced Elephas rules block in CLAUDE.md / AGENTS.md")
    inst.add_argument("--dry-run", action="store_true", help="preview changes without writing files")
    inst.add_argument("--uninstall", action="store_true", help="remove Elephas-managed entries cleanly")
    inst.add_argument("--json", action="store_true")
    sub.add_parser(
        "mcp", help="run agent tools over stdio (install the agent extra)"
    ).add_argument("--gpu", action="store_true")
    args = p.parse_args(argv)
    try:
        run(args)
    except (ValueError, KeyError, OSError, ImportError) as exc:
        p.exit(1, f"elephas: {exc}\n")


def _object(path):
    from .preflight import read_object

    if str(path) == "-":
        return read_object(sys.stdin)
    with path.open(encoding="utf-8") as stream:
        return read_object(stream)


def _report(report):
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["ok"]:
        raise SystemExit(2)


def run(a):
    if a.cmd in {"learn", "review", "unlearn", "replay"}:
        from .corrections import learn, replay, review, withdraw

        path = a.db or home() / "notebook.sqlite"
        base = os.getenv("ELEPHAS_SPARK_URL")
        book = Notebook(path, read_only=a.cmd in {"review", "replay"})
        if a.cmd == "learn":
            data = _object(a.file)
            if set(data) != {"receipt", "subject", "action", "prior", "quote"}:
                raise ValueError("Provide receipt, subject, action, prior and quote")
            result = learn(book, spark_url=base, **data)
        elif a.cmd == "review":
            data = _object(a.file)
            if set(data) != {"claims"}:
                raise ValueError("Provide a claims array")
            result = review(book, data["claims"], spark_url=base)
        elif a.cmd == "unlearn":
            result = withdraw(book, a.receipt)
        else:
            result = replay(book, spark_url=base)
        print(json.dumps(result, ensure_ascii=False))
        return
    if a.cmd in {"bind", "unbind", "guard"}:
        from .guard import run_command

        return run_command(a.db or home() / "notebook.sqlite", a, _object)
    if a.cmd == "preflight":
        from .preflight import preflight

        path = a.db or home() / "notebook.sqlite"
        if not path.is_file():
            return _report({"ok": False, "reason": "notebook_missing"})
        import sqlite3

        action = _object(a.action_file)
        try:
            report = preflight(Notebook(path, read_only=True), a.topic, a.checkpoint_id, action)
        except (sqlite3.Error, IndexError, KeyError, json.JSONDecodeError):
            report = {"ok": False, "reason": "notebook_unavailable"}
        return _report(report)
    if a.cmd == "verify":
        if a.spark:
            from .spark import verify_receipts

            if a.db is not None:
                raise ValueError("Choose --spark or --db")
            text = None
            if a.summary_file is not None:
                text = sys.stdin.read() if str(a.summary_file) == "-" else a.summary_file.read_text(encoding="utf-8")
                if not text.strip():
                    raise ValueError("Please supply a non-empty summary")
            choice = _object(a.choice_file) if a.choice_file is not None else None
            report = verify_receipts(os.getenv("ELEPHAS_SPARK_URL"), a.receipts, summary=text, choice=choice)
        else:
            if a.choice_file is not None:
                raise ValueError("Choice verification requires --spark")
            if a.summary_file is not None:
                raise ValueError("For local summary checks use resume --summary-file")
            path = a.db or home() / "notebook.sqlite"
            if not path.is_file():
                raise ValueError("Select an existing notebook to verify receipts")
            report = Notebook.verify_existing(path, a.receipts)
        return _report(report)
    if a.cmd == "rescue":
        from .rescue import SUMMARIES, replay

        if a.rule is not None and a.summary is None:
            raise ValueError("--rule requires --summary")
        result = replay(SUMMARIES["stale"] if a.summary is None else a.summary, budget=a.budget, rule=a.rule)
        if a.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print("Disposable demo · SQLite · no model calls")
            print(f"\nIncoming summary\n  {result['summary']}\n")
            print(result["brief"])
            audit = result["audit"]
            if audit["checked_items"] > 0 and audit["preserved_count"] == audit["checked_items"]:
                print("\nNo discrepancy detected. Compare the wording before acting.")
            print(f"\nEstimated brief size {result['estimated_tokens']} / {result['budget']} tokens")
        return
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
    if a.cmd == "install":
        from .install import install_claude_code, install_codex

        if a.global_scope and a.project:
            raise ValueError("Choose one of --global and --project")
        if a.db is not None:
            a.db = a.db.expanduser().resolve()
        if a.target == "claude-code":
            res = install_claude_code(
                project_dir=a.project,
                global_scope=a.global_scope,
                archive_tools=a.archive_tools,
                db_path=a.db,
                budget=a.budget,
                threshold=a.threshold,
                guide=a.guide,
                dry_run=a.dry_run,
                uninstall=a.uninstall,
            )
        else:
            res = install_codex(
                config_path=a.config,
                hooks=a.hooks or a.archive_tools,
                archive_tools=a.archive_tools,
                budget=a.budget,
                threshold=a.threshold,
                project_dir=a.project,
                db_path=a.db,
                guide=a.guide,
                dry_run=a.dry_run,
                uninstall=a.uninstall,
            )
        if a.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            target_path = res.get("settings_path") or res.get("config_path")
            verb = ("Would update" if a.dry_run else "Updated") if res["changed"] else "Already up to date"
            print(f"{verb} ({res['target']} {res['action']}): {target_path}")
            if res.get("backup"):
                print(f"  backup: {res['backup']}")
            if res.get("guide"):
                print(f"  guide:  {res['guide']['path']} (changed={res['guide']['changed']})")
            if res.get("target") == "claude-code" and res.get("action") == "install":
                if not res.get("cli_on_path"):
                    print("  note:   `elephas` is not on PATH yet — run `uv tool install elephas-mcp` so hooks execute.")
                if a.db is not None:
                    print(f"  mcp:    keep MCP on the same DB: {res['mcp_match_command']}")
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
            receipts=a.receipt,
            spark_receipts=a.spark_receipt,
            action=_object(a.action_file) if a.action_file is not None else None,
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
    elif a.cmd == "revert":
        out = book.revert(a.id, reason=a.reason)
        if a.json:
            print(json.dumps(out, ensure_ascii=False, indent=2))
        else:
            restored = out.get("restored") or {}
            print(f"Reverted {a.id} -> restored {restored.get('id', '?')}: {restored.get('quote', '')}")
    elif a.cmd == "expand":
        out = book.expand_observation(a.obs_id, query=a.query, offset=a.offset, limit=a.limit)
        print(json.dumps(out, ensure_ascii=False, indent=2) if a.json else out["content"])
    elif a.cmd == "consolidate":
        from .consolidate import consolidate

        if a.rollback:
            from .consolidate import rollback_consolidation

            report = rollback_consolidation(book, a.rollback)
        else:
            manifest = a.manifest
            if a.apply and not manifest:
                from uuid import uuid4

                manifest = book.path.with_name(f"rollback-{uuid4().hex}.json")
            report = consolidate(book, dry_run=not a.apply, manifest_path=manifest)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif a.cmd == "original":
        _, data = book.asset(a.id)
        with a.file.open("xb") as stream:
            stream.write(data)
    elif a.cmd == "index":
        print(f"Indexed {engine.sync(book)} memories")
    elif a.cmd == "forget-chain":
        book.forget(a.id)
    elif a.cmd == "hook":
        if a.event == "doctor":
            from .install import hook_doctor

            report = hook_doctor(book, settings_path=a.settings)
            if a.json:
                print(json.dumps(report, ensure_ascii=False, indent=2))
            else:
                for chk in report["checks"]:
                    badge = "PASS" if chk["ok"] else "WARN"
                    print(f"[{badge}] {chk['name']}: {chk['detail']}")
            if not report["ok"]:
                raise SystemExit(1)
            return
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
        "doctor", "demo", "rescue", "serve", "remember", "revise", "from-turn",
        "recall", "pack", "checkpoint", "verify", "preflight", "bind", "unbind", "guard", "resume", "history", "revert", "expand", "consolidate", "original",
        "index", "forget-chain", "hook", "install", "mcp",
    }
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
        elif not mcp_args and (raw[i] in known or raw[i] == "--version"):
            return main([*root_args, *raw[i:]])
        else:
            mcp_args.append(raw[i])
            i += 1
    return main([*root_args, "mcp", *mcp_args])


if __name__ == "__main__":
    main()
