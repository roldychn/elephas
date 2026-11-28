import argparse
import json
import os
from pathlib import Path

from .store import Notebook, iso


def home():
    return Path(
        os.environ.get("FIELDNOTE_HOME", Path.home() / ".local" / "share" / "fieldnote")
    )


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="fieldnote",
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
    recall.add_argument("--limit", type=int, default=8)
    recall.add_argument("--json", action="store_true")
    sub.add_parser("history").add_argument("id")
    export = sub.add_parser("original")
    export.add_argument("id")
    export.add_argument("file", type=Path)
    sub.add_parser("index", help="compute missing Nemotron embeddings")
    sub.add_parser(
        "forget-chain",
        help="erase an entire revision chain and its unreferenced assets",
    ).add_argument("id")
    sub.add_parser(
        "mcp", help="run agent tools over stdio (install the agent extra)"
    ).add_argument("--gpu", action="store_true")
    args = p.parse_args(argv)
    try:
        run(args)
    except (ValueError, KeyError, OSError, ImportError) as exc:
        p.exit(1, f"fieldnote: {exc}\n")


def run(a):
    if a.cmd == "doctor":
        from .doctor import doctor

        doctor(a.check, a.json)
        return
    if a.cmd == "recall" and a.spark:
        from .spark import search

        if a.history or a.as_of or a.image or a.gpu or not a.query.strip():
            raise ValueError(
                "Spark accepts text queries with a scope; local history, image input and GPU flags apply to a local notebook"
            )
        rows = search(os.getenv("FIELDNOTE_SPARK_URL"), a.query, a.scope, a.limit)
        print(json.dumps(rows, ensure_ascii=False, indent=2))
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
        )
        if a.json:
            print(json.dumps(rows, ensure_ascii=False, indent=2))
        else:
            for r in rows:
                print(
                    f"{r['id']}  {r['title']}\n  {r['quote']}\n  {r['source']} · {iso(r['at'])}"
                )
            if not rows:
                print("No matching evidence.")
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
    elif a.cmd == "mcp":
        from .agent import start

        start(book, engine)
