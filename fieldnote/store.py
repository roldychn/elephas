"""A memory and its evidence commit together. Revision links are append-only."""

import hashlib
import io
import json
import re
import sqlite3
import time
import unicodedata
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageOps

MAX_IMAGE = 12 * 1024 * 1024
ID_RE = re.compile(r"[a-f0-9]{32}")
CJK = r"\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af"
WORDS = re.compile(rf"[{CJK}]+|[^\W_]+", re.UNICODE)


def tokens(text):
    terms = []
    for part in WORDS.findall(unicodedata.normalize("NFKC", text).casefold()):
        if re.fullmatch(f"[{CJK}]+", part):
            terms.extend(part[i : i + 2] for i in range(len(part) - 1))
            terms.extend(part)
        else:
            terms.append(part)
    return terms


def timestamp(value):
    if value is None:
        return time.time()
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("Specify a timezone, e.g. 2025-01-01T12:00:00Z")
    return dt.timestamp()


def iso(value):
    return (
        datetime.fromtimestamp(value, timezone.utc).isoformat().replace("+00:00", "Z")
    )


def image_info(data):
    if not data or len(data) > MAX_IMAGE:
        raise ValueError("Images must be between 1 byte and 12 MiB")
    try:
        with Image.open(io.BytesIO(data)) as im:
            if (
                im.format not in {"PNG", "JPEG", "WEBP"}
                or im.width * im.height > 24_000_000
            ):
                raise ValueError("Use a JPEG, PNG or WebP image up to 24 megapixels")
            mime = Image.MIME[im.format]
            small = (
                ImageOps.exif_transpose(im)
                .convert("L")
                .resize((9, 8), Image.Resampling.LANCZOS)
            )
            px = list(small.getdata())
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Unreadable or oversized image") from exc
    bits = sum(
        (px[9 * y + x] > px[9 * y + x + 1]) << (8 * y + x)
        for y in range(8)
        for x in range(8)
    )
    return hashlib.sha256(data).hexdigest(), mime, f"{bits:016x}"


class Notebook:
    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not self.path.exists():
            self.path.touch(mode=0o600, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS assets(hash TEXT PRIMARY KEY, mime TEXT NOT NULL,
                    fingerprint TEXT NOT NULL, bytes BLOB NOT NULL);
                CREATE TABLE IF NOT EXISTS notes(id TEXT PRIMARY KEY, title TEXT NOT NULL, quote TEXT NOT NULL,
                    context TEXT NOT NULL, source TEXT NOT NULL, role TEXT NOT NULL, at REAL NOT NULL,
                    image TEXT REFERENCES assets(hash), parent TEXT UNIQUE REFERENCES notes(id) ON DELETE CASCADE);
                CREATE INDEX IF NOT EXISTS notes_at ON notes(at);
                CREATE VIRTUAL TABLE IF NOT EXISTS lex USING fts5(title, quote, context, source);
                CREATE TABLE IF NOT EXISTS vectors(note TEXT REFERENCES notes(id) ON DELETE CASCADE,
                    model TEXT, value BLOB NOT NULL, PRIMARY KEY(note,model));
                CREATE TRIGGER IF NOT EXISTS lex_delete AFTER DELETE ON notes BEGIN
                    DELETE FROM lex WHERE rowid=old.rowid;
                END;
            """)

    @contextmanager
    def connect(self, write=False):
        db = sqlite3.connect(self.path, timeout=20)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        finally:
            db.close()

    def remember(
        self,
        *,
        title,
        quote,
        source,
        context=None,
        role="owner",
        image=None,
        replaces=None,
        at=None,
    ):
        context = quote if context is None else context
        for label, val, bound in (
            ("title", title, 240),
            ("quote", quote, 12000),
            ("source", source, 512),
            ("context", context, 32000),
        ):
            if not isinstance(val, str) or not val.strip() or len(val) > bound:
                raise ValueError(f"Invalid {label} (maximum {bound} characters)")
        if role not in {"owner", "reference"} or quote not in context:
            raise ValueError(
                "Choose owner or reference and quote an exact span of the source message"
            )
        digest, mime, fingerprint = (
            image_info(image) if image is not None else (None, None, None)
        )
        stamp = timestamp(at)
        identity = [
            title,
            quote,
            context,
            source,
            role,
            digest,
            replaces,
            stamp if at is not None else None,
        ]
        uid = hashlib.sha256(
            json.dumps(identity, ensure_ascii=False).encode()
        ).hexdigest()[:32]
        with self.connect(write=True) as db:
            if db.execute("SELECT 1 FROM notes WHERE id=?", (uid,)).fetchone():
                return self.get(uid, db)
            stored_image = digest
            if replaces:
                old = self.get(replaces, db)
                if old["replaced_by"] or stamp <= old["at"] or old["role"] != role:
                    raise ValueError(
                        "A revision needs the current evidence, the same author role and a later date"
                    )
                stored_image = digest or old["image"]
            if image is not None:
                db.execute(
                    "INSERT OR IGNORE INTO assets VALUES(?,?,?,?)",
                    (digest, mime, fingerprint, image),
                )
            row = db.execute(
                "INSERT INTO notes VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    uid,
                    title,
                    quote,
                    context,
                    source,
                    role,
                    stamp,
                    stored_image,
                    replaces,
                ),
            )
            fields = [" ".join(tokens(v)) for v in (title, quote, context, source)]
            db.execute(
                "INSERT INTO lex(rowid,title,quote,context,source) VALUES(?,?,?,?,?)",
                (row.lastrowid, *fields),
            )
            return self.get(uid, db)

    select = """SELECT n.*, (SELECT id FROM notes c WHERE c.parent=n.id) AS replaced_by FROM notes n"""

    def get(self, uid, db=None):
        if db is None:
            with self.connect() as conn:
                return self.get(uid, conn)
        row = db.execute(self.select + " WHERE n.id=?", (uid,)).fetchone()
        if row is None:
            raise KeyError("Memory not found")
        return dict(row)

    def history(self, uid):
        with self.connect() as db:
            db.execute("BEGIN")
            item = self.get(uid, db)
            while item["parent"]:
                item = self.get(item["parent"], db)
            chain = [item]
            while chain[-1]["replaced_by"]:
                chain.append(self.get(chain[-1]["replaced_by"], db))
            return chain

    def forget(self, uid):
        with self.connect(write=True) as db:
            item = self.get(uid, db)
            while item["parent"]:
                item = self.get(item["parent"], db)
            db.execute("DELETE FROM notes WHERE id=?", (item["id"],))
            db.execute(
                "DELETE FROM assets WHERE NOT EXISTS (SELECT 1 FROM notes WHERE image=assets.hash)"
            )

    def asset(self, uid):
        with self.connect() as db:
            row = db.execute(
                "SELECT mime,bytes FROM assets JOIN notes ON notes.image=assets.hash WHERE notes.id=?",
                (uid,),
            ).fetchone()
            if row is None:
                raise KeyError("Image not found")
            return row["mime"], row["bytes"]

    @staticmethod
    def filter(scope, history, moment):
        if scope not in {"all", "owner", "images"}:
            raise ValueError("Unknown search scope")
        terms, args = [], []
        if not history or moment is not None:
            t = timestamp(moment)
            terms.extend(
                [
                    "n.at<=?",
                    "NOT EXISTS (SELECT 1 FROM notes c WHERE c.parent=n.id AND c.at<=?)",
                ]
            )
            args.extend([t, t])
        if scope == "owner":
            terms.append("n.role='owner'")
        if scope == "images":
            terms.append("n.image IS NOT NULL")
        return " AND ".join(terms) or "1", args

    def search(
        self,
        query="",
        *,
        scope="all",
        history=False,
        as_of=None,
        limit=30,
        picture=None,
        engine=None,
        offset=0,
        revisions=False,
    ):
        if not isinstance(query, str) or len(query) > 1200 or not 1 <= limit <= 100:
            raise ValueError("Search accepts up to 1200 characters and 1–100 results")
        if not isinstance(offset, int) or offset < 0:
            raise ValueError("Invalid offset")
        where, args = self.filter(scope, history, as_of)
        if revisions:
            where += " AND (n.parent IS NOT NULL OR EXISTS (SELECT 1 FROM notes c WHERE c.parent=n.id))"
        if engine is not None and (query.strip() or picture is not None):
            engine.sync(self)
        if picture is not None:
            _, _, fingerprint = image_info(picture)
            where += " AND n.image IS NOT NULL"
        with self.connect() as db:
            db.execute("BEGIN")
            if not query.strip() and picture is None:
                return [
                    dict(r)
                    for r in db.execute(
                        self.select
                        + " WHERE "
                        + where
                        + " ORDER BY n.at DESC,n.id LIMIT ? OFFSET ?",
                        [*args, limit, offset],
                    )
                ]
            if picture is not None and engine is None:
                rows = db.execute(
                    self.select.replace("n.*,", "a.fingerprint,n.*,")
                    + " JOIN assets a ON a.hash=n.image WHERE "
                    + where
                    + " ORDER BY n.at DESC",
                    args,
                )
                ranked = sorted(
                    rows,
                    key=lambda r: (
                        int(r["fingerprint"], 16) ^ int(fingerprint, 16)
                    ).bit_count(),
                )
                return [dict(r) for r in ranked[offset : offset + limit]]
            terms = list(dict.fromkeys(tokens(query)))[:96]
            lexical = []
            if terms:
                sql = (
                    self.select
                    + " JOIN lex ON lex.rowid=n.rowid WHERE lex MATCH ? AND "
                    + where
                    + " ORDER BY bm25(lex,4,3,1,0.5),n.at DESC,n.id LIMIT ?"
                )
                lexical = [
                    dict(r)
                    for r in db.execute(
                        sql,
                        [
                            " OR ".join('"' + t + '"' for t in terms),
                            *args,
                            -1 if engine is not None else limit + offset,
                        ],
                    )
                ]
            if engine is None:
                return lexical[offset : offset + limit]
            return engine.rank(
                db, self.select, where, args, lexical, query, picture, limit + offset
            )[offset:]
