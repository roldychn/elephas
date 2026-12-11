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
_QUERY_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "did", "do", "does",
    "for", "from", "had", "has", "have", "how", "i", "if", "in", "is", "it", "its",
    "me", "my", "of", "on", "or", "our", "should", "that", "the", "their", "them",
    "these", "they", "this", "to", "us", "was", "we", "were", "what", "when",
    "where", "which", "who", "why", "will", "with", "would", "you", "your",
    "的", "了", "是", "在", "和", "与", "或", "有", "就", "也", "都", "把", "被",
    "吗", "呢", "吧", "啊", "请", "帮", "我", "你", "他", "她", "它", "们", "这", "那",
})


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


def annotate(row):
    item = dict(row)
    item["pinned"] = bool(item.get("pinned", 0))
    item["recorded_at"] = iso(item["at"])
    item["status"] = "superseded" if item.get("replaced_by") else "current"
    return item


def base_cautions(item):
    cautions = []
    if item.get("replaced_by"):
        cautions.append("superseded_revision")
    if item.get("role") == "reference":
        cautions.append("reference_not_owner_decision")
    return cautions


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
            px = small.tobytes()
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
            cols = {r["name"] for r in db.execute("PRAGMA table_info(notes)")}
            if "pinned" not in cols:
                db.execute("ALTER TABLE notes ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS checkpoints(
                    id TEXT PRIMARY KEY,
                    topic TEXT NOT NULL,
                    goal TEXT NOT NULL,
                    next_step TEXT NOT NULL DEFAULT '',
                    rejected TEXT NOT NULL DEFAULT '[]',
                    open_questions TEXT NOT NULL DEFAULT '[]',
                    source TEXT NOT NULL DEFAULT '',
                    at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS checkpoints_topic_at ON checkpoints(topic, at DESC);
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
        pinned=None,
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
            is_pinned = bool(pinned) if pinned is not None else False
            if replaces:
                old = self.get(replaces, db)
                if old["replaced_by"] or stamp <= old["at"] or old["role"] != role:
                    raise ValueError(
                        "A revision needs the current evidence, the same author role and a later date"
                    )
                stored_image = digest or old["image"]
                if pinned is None:
                    is_pinned = bool(old.get("pinned", False))
            if image is not None:
                db.execute(
                    "INSERT OR IGNORE INTO assets VALUES(?,?,?,?)",
                    (digest, mime, fingerprint, image),
                )
            row = db.execute(
                "INSERT INTO notes(id,title,quote,context,source,role,at,image,parent,pinned) VALUES(?,?,?,?,?,?,?,?,?,?)",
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
                    1 if is_pinned else 0,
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
        return annotate(row)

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


    def save_checkpoint(
        self,
        *,
        topic,
        goal,
        next_step="",
        rejected=None,
        open_questions=None,
        source="",
        at=None,
    ):
        for label, val, bound, required in (
            ("topic", topic, 160, True),
            ("goal", goal, 2000, True),
            ("next_step", next_step or "", 2000, False),
            ("source", source or "", 512, False),
        ):
            if not isinstance(val, str) or len(val) > bound or (required and not val.strip()):
                raise ValueError(f"Invalid {label} (maximum {bound} characters)")
        rej = [str(x).strip() for x in (rejected or []) if str(x).strip()][:30]
        oq = [str(x).strip() for x in (open_questions or []) if str(x).strip()][:30]
        stamp = timestamp(at)
        identity = [topic.strip(), goal.strip(), (next_step or "").strip(), rej, oq, (source or "").strip(), stamp]
        uid = hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode()).hexdigest()[:32]
        with self.connect(write=True) as db:
            db.execute(
                "INSERT OR REPLACE INTO checkpoints(id,topic,goal,next_step,rejected,open_questions,source,at) VALUES(?,?,?,?,?,?,?,?)",
                (
                    uid,
                    topic.strip(),
                    goal.strip(),
                    (next_step or "").strip(),
                    json.dumps(rej, ensure_ascii=False),
                    json.dumps(oq, ensure_ascii=False),
                    (source or "").strip(),
                    stamp,
                ),
            )
            row = db.execute("SELECT * FROM checkpoints WHERE id=?", (uid,)).fetchone()
        return self._format_checkpoint(row)

    @staticmethod
    def _format_checkpoint(row):
        return {
            "id": row["id"],
            "topic": row["topic"],
            "goal": row["goal"],
            "next_step": row["next_step"],
            "rejected": json.loads(row["rejected"]),
            "open_questions": json.loads(row["open_questions"]),
            "source": row["source"],
            "at": row["at"],
            "recorded_at": iso(row["at"]),
        }

    def latest_checkpoint(self, topic=None):
        with self.connect() as db:
            if topic and topic.strip():
                row = db.execute(
                    "SELECT * FROM checkpoints WHERE lower(topic)=lower(?) ORDER BY at DESC, id DESC LIMIT 1",
                    (topic.strip(),),
                ).fetchone()
            else:
                row = db.execute(
                    "SELECT * FROM checkpoints ORDER BY at DESC, id DESC LIMIT 1"
                ).fetchone()
        return self._format_checkpoint(row) if row is not None else None

    def list_checkpoints(self, limit=10):
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM checkpoints ORDER BY at DESC, id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._format_checkpoint(r) for r in rows]

    def pinned_current(self, *, scope="owner", as_of=None, limit=20):
        where, args = self.filter(scope, False, as_of)
        where += " AND n.pinned=1"
        with self.connect() as db:
            return [
                annotate(r)
                for r in db.execute(
                    self.select
                    + " WHERE "
                    + where
                    + " ORDER BY n.at DESC,n.id LIMIT ?",
                    [*args, limit],
                )
            ]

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
        allow_low_confidence=False,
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
                    annotate(r)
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
                    (
                        (
                            (int(r["fingerprint"], 16) ^ int(fingerprint, 16)).bit_count(),
                            r,
                        )
                        for r in rows
                    ),
                    key=lambda pair: pair[0],
                )
                out = []
                for dist, r in ranked[offset : offset + limit]:
                    item = annotate(r)
                    item["match_mode"] = "fingerprint"
                    item["hamming_distance"] = dist
                    item["cautions"] = base_cautions(item)
                    out.append(item)
                return out
            raw_terms = list(dict.fromkeys(tokens(query)))
            filtered_terms = [t for t in raw_terms if t not in _QUERY_STOPWORDS]
            terms = (filtered_terms or raw_terms)[:96]
            lexical = []
            if terms:
                sql = (
                    self.select
                    + " JOIN lex ON lex.rowid=n.rowid WHERE lex MATCH ? AND "
                    + where
                    + " ORDER BY bm25(lex,4,3,1,0.5),n.at DESC,n.id LIMIT ?"
                )
                lexical = [
                    annotate(r)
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
                out = []
                for item in lexical[offset : offset + limit]:
                    item["match_mode"] = "fts5"
                    item["relevance"] = "lexical"
                    item["cautions"] = base_cautions(item)
                    out.append(item)
                return out
            return engine.rank(
                db,
                self.select,
                where,
                args,
                lexical,
                query,
                picture,
                limit + offset,
                allow_low_confidence=allow_low_confidence,
            )[offset:]
