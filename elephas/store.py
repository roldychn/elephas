"""A memory and its evidence commit together. Revision links are append-only."""

import hashlib
import io
import json
import re
import sqlite3
import time
import unicodedata
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import local

from PIL import Image, ImageOps

MAX_IMAGE = 12 * 1024 * 1024
ID_RE = re.compile(r"[a-f0-9]{32}")
MAX_CHECKPOINT_RECEIPTS = 50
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


_SWITCH_CUE_RE = re.compile(
    r"(?:改为|切换为|切回|迁移到|替换为|取代|弃用|废止|不再使用|恢复为|回滚到|改用|"
    r"switch(?:ed)?\s+to|migrat(?:ed|e)\s+to|replac(?:ed|ing)|supersed(?:ed|es)|"
    r"deprecat(?:ed|es)|revert(?:ed)?\s+to|restor(?:ed|es)|no\s+longer|instead\s+of)",
    re.I,
)
_NEGATION_TOKENS = (
    "不要", "禁止", "严禁", "不再", "取消", "关闭", "禁用", "停止", "废止", "移除", "删除",
    "never", "disable", "disabled", "forbid", "stop", "remove", "no longer", "not ",
)
_SLOT_PATTERNS = (
    ("port", re.compile(r"(?:端口|port)\s*[:=：]?\s*(\d{2,5})|:(\d{4,5})\b", re.I)),
    ("ip", re.compile(r"\b(\d{1,3}(?:\.\d{1,3}){3})\b")),
    ("db_engine", re.compile(r"\b(sqlite|postgres(?:ql)?|mysql|redis|lancedb|qdrant|chroma|milvus|duckdb|mongodb)\b", re.I)),
    ("protocol", re.compile(r"\b(rest|graphql|grpc|websocket|mcp|stdio|http|https)\b", re.I)),
    ("framework", re.compile(r"\b(fastapi|flask|django|nextjs|next\.js|react|vue|svelte(?:kit)?|swiftui|uikit|vllm|sglang|ollama)\b", re.I)),
)


def detect_symbolic_conflict(new_text, old_text):
    """Cheap O(1) symbolic conflict check between two similar notes (zero LLM cost)."""
    if not new_text or not old_text or new_text.strip() == old_text.strip():
        return False, ""
    new_slots, old_slots = {}, {}
    for name, rx in _SLOT_PATTERNS:
        nv = {next((g for g in m.groups() if g), "").lower() for m in rx.finditer(new_text)}
        ov = {next((g for g in m.groups() if g), "").lower() for m in rx.finditer(old_text)}
        nv.discard("")
        ov.discard("")
        if nv:
            new_slots[name] = nv
        if ov:
            old_slots[name] = ov
    divergent = [
        k for k in sorted(set(new_slots) & set(old_slots))
        if new_slots[k] != old_slots[k] and not new_slots[k].issubset(old_slots[k])
    ]
    has_switch = bool(_SWITCH_CUE_RE.search(new_text))
    la, lb = new_text.casefold(), old_text.casefold()
    flipped = any(t in la for t in _NEGATION_TOKENS) != any(t in lb for t in _NEGATION_TOKENS)
    if has_switch and (divergent or flipped):
        return True, f"switch_cue+{','.join(divergent) or 'polarity_flip'}"
    if divergent:
        return True, f"slot_divergence:{','.join(divergent)}"
    if flipped:
        return True, "polarity_flip"
    return False, ""


def _make_observation_stub(tool_name, content, obs_id, metadata=None):
    lines = content.splitlines()
    n_bytes = len(content.encode("utf-8", errors="ignore"))
    toks = max(1, len(content) // 4)
    meta = metadata or {}
    parts = []
    if "exit_code" in meta:
        parts.append(f"exit={meta['exit_code']}")
    if meta.get("command"):
        parts.append(f"cmd=`{str(meta['command']).strip()[:60]}`")
    errs = [ln.strip() for ln in lines if re.search(r"\b(error|failed|exception|traceback|fatal)\b", ln, re.I)]
    oks = [ln.strip() for ln in lines if re.search(r"\b(pass|passed|ok|success|completed)\b", ln, re.I)]
    head = next((ln.strip() for ln in lines if ln.strip()), "")[:100]
    sig = errs[-1][:110] if errs else (oks[-1][:110] if oks else head)
    extra = (" | " + ", ".join(parts)) if parts else ""
    line1 = f"[OBS-FOLDED obs://{obs_id}] tool={tool_name} ({len(lines)} lines, {n_bytes}B, ~{toks} tok){extra}"
    if sig:
        return f"{line1}\n  signal={sig}\n  Call expand_observation('{obs_id}') for verbatim details."
    return f"{line1}\n  Call expand_observation('{obs_id}') for verbatim details."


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


def _receipt_id(value):
    if not isinstance(value, str):
        return None
    uid = value.strip().removeprefix("ev://")
    return uid if ID_RE.fullmatch(uid) else None


def _receipt_values(receipts):
    if not isinstance(receipts, (list, tuple)) or len(receipts) > MAX_CHECKPOINT_RECEIPTS:
        raise ValueError(f"Provide a list of up to {MAX_CHECKPOINT_RECEIPTS} memory receipts")
    return receipts


def annotate(row):
    item = dict(row)
    item.pop("_rowid", None)
    contested = item.pop("_contested", False)
    item["pinned"] = bool(item.get("pinned", 0))
    item["recorded_at"] = iso(item["at"])
    raw_status = str(item.get("status") or "current")
    if raw_status == "reverted":
        item["status"] = "reverted"
        item["conflict_status"] = "reverted"
    elif item.get("replaced_by") or raw_status == "superseded":
        item["status"] = "superseded"
        item["conflict_status"] = "superseded"
    elif contested or raw_status == "contested":
        item["status"] = "current"
        item["conflict_status"] = "contested"
    elif item.get("reverted_child"):
        item["status"] = "current"
        item["conflict_status"] = "reverted_active"
    else:
        item["status"] = "current"
        item["conflict_status"] = "authoritative" if item.get("role") == "owner" else "reference"
    return item


def base_cautions(item):
    cautions = []
    if item.get("status") == "reverted":
        cautions.append("reverted_revision")
    elif item.get("replaced_by") or item.get("status") == "superseded":
        cautions.append("superseded_revision")
    if item.get("conflict_status") == "contested":
        cautions.append("contested_belief")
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
    def __init__(self, path, *, read_only=False):
        self._reader = local()
        self.path = Path(path).expanduser().resolve()
        self._read_only = read_only
        if read_only:
            if not self.path.is_file():
                raise ValueError("Select an existing notebook")
            return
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
                    image TEXT REFERENCES assets(hash), parent TEXT REFERENCES notes(id) ON DELETE CASCADE,
                    pinned INTEGER NOT NULL DEFAULT 0, status TEXT NOT NULL DEFAULT 'current');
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
            if "status" not in cols:
                db.execute("ALTER TABLE notes ADD COLUMN status TEXT NOT NULL DEFAULT 'current'")
            # Migrate legacy inline `parent TEXT UNIQUE` schema to a partial unique index
            # so A -> B -> revert(B) -> C (replaces=A) succeeds while concurrent active heads stay blocked.
            tbl_sql_row = db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='notes'").fetchone()
            tbl_sql = (tbl_sql_row["sql"] or "") if tbl_sql_row else ""
            if "parent TEXT UNIQUE" in tbl_sql:
                db.execute("PRAGMA foreign_keys=OFF")
                db.execute("DROP TRIGGER IF EXISTS lex_delete")
                db.executescript("""
                    CREATE TABLE notes_v4(
                        id TEXT PRIMARY KEY,
                        title TEXT NOT NULL,
                        quote TEXT NOT NULL,
                        context TEXT NOT NULL,
                        source TEXT NOT NULL,
                        role TEXT NOT NULL,
                        at REAL NOT NULL,
                        image TEXT REFERENCES assets(hash),
                        parent TEXT REFERENCES notes(id) ON DELETE CASCADE,
                        pinned INTEGER NOT NULL DEFAULT 0,
                        status TEXT NOT NULL DEFAULT 'current'
                    );
                    INSERT INTO notes_v4(rowid,id,title,quote,context,source,role,at,image,parent,pinned,status)
                    SELECT rowid,id,title,quote,context,source,role,at,image,parent,pinned,status FROM notes;
                    DROP TABLE notes;
                    ALTER TABLE notes_v4 RENAME TO notes;
                    CREATE INDEX IF NOT EXISTS notes_at ON notes(at);
                    CREATE TRIGGER IF NOT EXISTS lex_delete AFTER DELETE ON notes BEGIN
                        DELETE FROM lex WHERE rowid=old.rowid;
                    END;
                """)
                db.execute("PRAGMA foreign_keys=ON")
            db.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS notes_live_parent "
                "ON notes(parent) WHERE parent IS NOT NULL AND status != 'reverted'"
            )
            db.executescript("""
                CREATE TABLE IF NOT EXISTS conflicts(
                    id TEXT PRIMARY KEY,
                    from_note TEXT NOT NULL,
                    to_note TEXT NOT NULL,
                    edge_type TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS conflicts_from ON conflicts(from_note);
                CREATE INDEX IF NOT EXISTS conflicts_to ON conflicts(to_note);
                CREATE TABLE IF NOT EXISTS observations(
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL DEFAULT '',
                    tool_name TEXT NOT NULL DEFAULT 'tool',
                    stub TEXT NOT NULL,
                    content TEXT NOT NULL,
                    content_bytes INTEGER NOT NULL DEFAULT 0,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS obs_session ON observations(session_id, at DESC);
            """)
            db.executescript("""
                CREATE TABLE IF NOT EXISTS checkpoints(
                    id TEXT PRIMARY KEY,
                    topic TEXT NOT NULL,
                    goal TEXT NOT NULL,
                    next_step TEXT NOT NULL DEFAULT '',
                    rejected TEXT NOT NULL DEFAULT '[]',
                    open_questions TEXT NOT NULL DEFAULT '[]',
                    source TEXT NOT NULL DEFAULT '',
                    at REAL NOT NULL,
                    receipts TEXT NOT NULL DEFAULT '[]',
                    spark_receipts TEXT NOT NULL DEFAULT '[]',
                    action_digest TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS checkpoints_topic_at ON checkpoints(topic, at DESC);
            """)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(checkpoints)")}
            defaults = {"receipts": "[]", "spark_receipts": "[]", "action_digest": ""}
            if not defaults.keys() <= columns:
                # Another process may be opening this older notebook at the same time.
                db.execute("BEGIN IMMEDIATE")
                columns = {row["name"] for row in db.execute("PRAGMA table_info(checkpoints)")}
                for name, default in defaults.items():
                    if name not in columns:
                        db.execute(f"ALTER TABLE checkpoints ADD COLUMN {name} TEXT NOT NULL DEFAULT '{default}'")

    @contextmanager
    def connect(self, write=False):
        if not write and self.in_read_snapshot:
            yield self._reader.db
            return
        if self._read_only and write:
            raise ValueError("This notebook was opened for verification only")
        db = (sqlite3.connect(f"{self.path.as_uri()}?mode=ro", uri=True, timeout=3)
              if self._read_only else sqlite3.connect(self.path, timeout=20))
        db.row_factory = sqlite3.Row
        try:
            if self._read_only:
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA foreign_keys=ON")
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        finally:
            db.close()

    @property
    def in_read_snapshot(self):
        return hasattr(self._reader, "db")

    @contextmanager
    def read_snapshot(self):
        """Share one WAL read transaction across nested synchronous notebook reads."""
        if self.in_read_snapshot:
            yield self._reader.db
            return
        with self.connect() as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN")
            self._reader.db = db
            try:
                yield db
            finally:
                del self._reader.db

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
        check_conflicts=False,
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
                last_revert = db.execute(
                    "SELECT MAX(at) FROM conflicts WHERE from_note=? AND edge_type='reverts'",
                    (replaces,),
                ).fetchone()[0]
                if (old["status"] != "current" or stamp <= old["at"] or old["role"] != role
                        or (last_revert is not None and stamp < last_revert)):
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
            conflict_warnings = []
            if check_conflicts and not replaces:
                # Cheap O(N) write-time symbolic conflict scan against active notes of same role
                siblings = db.execute(
                    self.select
                    + " WHERE n.id!=? AND n.role=? AND COALESCE(n.status,'current')='current' "
                    + "AND NOT EXISTS (SELECT 1 FROM notes c WHERE c.parent=n.id AND COALESCE(c.status,'current')!='reverted') "
                    + "ORDER BY n.at DESC LIMIT 40",
                    (uid, role),
                ).fetchall()
                new_terms = set(tokens(title + " " + quote)) - _QUERY_STOPWORDS
                for sib in siblings:
                    sib_terms = set(tokens(sib["title"] + " " + sib["quote"])) - _QUERY_STOPWORDS
                    overlap = len(new_terms & sib_terms) / max(1, min(len(new_terms), len(sib_terms)))
                    if overlap < 0.25:
                        continue
                    is_conf, reason = detect_symbolic_conflict(quote, sib["quote"])
                    if is_conf:
                        self._record_conflict_edge(db, uid, sib["id"], "contested_with", reason, stamp)
                        conflict_warnings.append({"id": sib["id"], "title": sib["title"], "reason": reason})
            item = self.get(uid, db)
            if conflict_warnings:
                item["conflict_warnings"] = conflict_warnings
            return item

    # Both ends of a conflict stay contested while both are active. A new
    # revision or a revert makes the old edge historical, without deleting it.
    _select_template = """SELECT n.*,
        (SELECT id FROM {table} c WHERE c.parent=n.id AND c.status!='reverted') AS replaced_by,
        (SELECT id FROM {table} c WHERE c.parent=n.id AND c.status='reverted'
            ORDER BY c.at DESC LIMIT 1) AS reverted_child,
        EXISTS(SELECT 1 FROM conflicts e JOIN {table} other
            ON other.id=CASE WHEN e.from_note=n.id THEN e.to_note ELSE e.from_note END
            WHERE {date_filter}(e.from_note=n.id OR e.to_note=n.id) AND e.edge_type='contested_with'
            AND other.status='current' AND NOT EXISTS (
                SELECT 1 FROM {table} h WHERE h.parent=other.id AND h.status!='reverted'
            )) AS _contested
        FROM {table} n"""

    select = _select_template.format(table="notes", date_filter="")

    @classmethod
    def select_at(cls, moment=None):
        """Use the same dated revision graph for ranking, status and history."""
        if moment is None:
            return cls.select
        # Only a parsed datetime's numeric timestamp is interpolated. Keeping
        # positional parameters free preserves the FTS and vector join contracts.
        t = timestamp(moment)
        snapshot = f"""WITH dated AS (
            SELECT rowid AS _rowid,id,title,quote,context,source,role,at,image,parent,pinned,
                CASE WHEN status IN ('reverted','superseded') AND EXISTS (
                    SELECT 1 FROM conflicts e WHERE e.from_note=notes.id AND e.at>{t}
                    AND e.edge_type=CASE notes.status WHEN 'reverted' THEN 'restores' ELSE 'merged_into' END
                ) THEN 'current' ELSE status END AS status
            FROM notes WHERE at<={t}
        ) """
        return snapshot + cls._select_template.format(table="dated", date_filter=f"e.at<={t} AND ")

    @staticmethod
    def lex_join(moment=None):
        key = "n._rowid" if moment is not None else "n.rowid"
        return f" JOIN lex ON lex.rowid={key} WHERE lex MATCH ? AND "

    def get(self, uid, db=None):
        if db is None:
            with self.connect() as conn:
                return self.get(uid, conn)
        row = db.execute(self.select + " WHERE n.id=?", (uid,)).fetchone()
        if row is None:
            raise KeyError("Memory not found")
        return annotate(row)

    @staticmethod
    def _record_conflict_edge(db, from_note, to_note, edge_type, reason, stamp):
        eid = hashlib.sha256(f"{from_note}|{edge_type}|{to_note}".encode()).hexdigest()[:24]
        db.execute(
            "INSERT OR REPLACE INTO conflicts(id,from_note,to_note,edge_type,reason,at) VALUES(?,?,?,?,?,?)",
            (eid, from_note, to_note, edge_type, reason, stamp),
        )
        return eid

    def revert(self, uid, *, reason="", at=None):
        """Explicitly revert a revision (B) and restore its parent (A) without deleting history."""
        stamp = timestamp(at)
        with self.connect(write=True) as db:
            target = self.get(uid, db)
            if target.get("status") == "reverted":
                restored = self.get(target["parent"], db) if target.get("parent") else None
                return {"reverted": target, "restored": restored, "already_reverted": True}
            if stamp < target["at"]:
                raise ValueError("Cannot revert before a revision was recorded")
            if target["status"] != "current":
                raise ValueError("Only the active head revision can be reverted")
            db.execute("UPDATE notes SET status='reverted' WHERE id=?", (uid,))
            restored = None
            if target.get("parent"):
                pid = target["parent"]
                db.execute("UPDATE notes SET status='current' WHERE id=?", (pid,))
                self._record_conflict_edge(db, pid, uid, "reverts", reason or "explicit_revert", stamp)
                self._record_conflict_edge(db, uid, pid, "restores", reason or "explicit_revert", stamp)
                restored = self.get(pid, db)
            else:
                self._record_conflict_edge(db, uid, uid, "restores", reason or "withdrawn", stamp)
            reverted = self.get(uid, db)
            return {
                "reverted": reverted,
                "restored": restored,
                "reason": reason,
                "history": self.history(uid, db=db),
            }

    def list_conflicts(self, *, edge_type=None, limit=50):
        with self.connect() as db:
            if edge_type:
                rows = db.execute(
                    "SELECT * FROM conflicts WHERE edge_type=? ORDER BY at DESC LIMIT ?",
                    (edge_type, limit),
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT * FROM conflicts ORDER BY at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def fetch_evidence(self, uids, *, include_history=True):
        """L1 Progressive Disclosure: batch fetch verbatim notes + lineage by uid or ev://<uid>."""
        items, missing = [], []
        with self.connect() as db:
            for raw in uids[:50]:
                uid = str(raw or "").removeprefix("ev://").strip()
                if not uid:
                    continue
                try:
                    item = self.get(uid, db)
                    if include_history:
                        item["history"] = self.history(uid, db=db)
                    items.append(item)
                except KeyError:
                    missing.append(uid)
        return {"items": items, "count": len(items), "missing": missing}

    def check_revisions(self, receipts, *, as_of=None):
        """Report whether the referenced versions were current at one SQLite snapshot.

        This is a version check for explicit dependencies, not a grant of authority.
        Missing and forgotten records share a status. No evidence text is returned.
        """
        with self.read_snapshot() as db:
            return self._read_revision_report(db, receipts, as_of=as_of)

    @classmethod
    def verify_existing(cls, path, receipts):
        """Verify receipts without initializing or migrating the selected notebook."""
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise ValueError("Select an existing notebook to verify receipts")
        try:
            with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=20)) as db:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA query_only=ON")
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("BEGIN")
                roles = {
                    "notes": {"id", "title", "quote", "context", "source", "role",
                              "at", "image", "parent", "pinned", "status"},
                    "conflicts": {"id", "from_note", "to_note", "edge_type", "reason", "at"},
                }
                for table, required in roles.items():
                    schema = db.execute(
                        "SELECT sql FROM sqlite_schema WHERE name=? AND type='table'", (table,),
                    ).fetchone()
                    if schema is None or not (schema["sql"] or "").upper().startswith("CREATE TABLE "):
                        raise ValueError("The selected database is not a supported Elephas notebook")
                    columns = {row["name"] for row in db.execute(f"PRAGMA table_info({table})")}
                    if not required.issubset(columns):
                        raise ValueError("The selected database is not a supported Elephas notebook")
                return cls._read_revision_report(db, receipts)
        except sqlite3.Error:
            raise ValueError("Cannot verify receipts in the selected database. Use an existing Elephas notebook.") from None

    @classmethod
    def _read_revision_report(cls, db, receipts, *, as_of=None):
        uids = [_receipt_id(receipt) for receipt in _receipt_values(receipts)]
        moment = as_of if as_of is not None else iso(time.time())
        select = cls.select_at(moment) + " WHERE n.id=?"
        as_of_stamp = timestamp(moment)
        items = []
        for uid in uids:
            if uid is None:
                items.append({"receipt": None, "status": "invalid", "current_receipt": None})
                continue
            status, current = cls._revision_at(db, select, uid, as_of_stamp)
            items.append({
                "receipt": f"ev://{uid}",
                "status": status,
                "current_receipt": f"ev://{current}" if current else None,
            })
        return {
            "ok": bool(items) and all(item["status"] == "current" for item in items),
            "checked_count": len(items),
            "items": items,
        }

    @staticmethod
    def _revision_at(db, select, uid, stamp):
        row = db.execute(select, (uid,)).fetchone()
        if row is None:
            if db.execute("SELECT 1 FROM notes WHERE id=? AND at>?", (uid, stamp)).fetchone():
                return "not_yet_recorded", None
            return "unavailable", None

        def status_for(row):
            if row["status"] not in {"current", "superseded", "reverted", "contested"}:
                return "unavailable"
            if row["status"] in {"superseded", "reverted"}:
                return row["status"]
            if row["replaced_by"]:
                return "superseded"
            return "contested" if row["_contested"] or row["status"] == "contested" else "current"

        original_status = status_for(row)
        visited = set()
        while row is not None and row["id"] not in visited:
            visited.add(row["id"])
            status = status_for(row)
            if status == "current":
                return original_status, row["id"]
            if status == "reverted":
                next_id = row["parent"]
            elif status == "superseded":
                next_id = row["replaced_by"]
                if not next_id:
                    merged = db.execute(
                        "SELECT to_note FROM conflicts WHERE from_note=? "
                        "AND edge_type='merged_into' AND at<=? ORDER BY at DESC, id DESC LIMIT 1",
                        (row["id"], stamp),
                    ).fetchone()
                    next_id = merged["to_note"] if merged else None
            else:
                break
            row = db.execute(select, (next_id,)).fetchone() if isinstance(next_id, str) and ID_RE.fullmatch(next_id) else None
        return original_status, None

    def spill_observation(self, content, *, tool_name="tool", session_id="", threshold_chars=1200, metadata=None, at=None):
        """Losslessly spill a bulky tool output into obs://<id> and return a 1-3 line compact stub."""
        raw = content or ""
        if len(raw) > 2 * 1024 * 1024 or len(raw.encode("utf-8")) > 2 * 1024 * 1024:
            return {"spilled": False, "reason": "exceeds_2_mib", "original_chars": len(raw),
                    "saved_chars": 0}
        if len(raw) <= max(120, int(threshold_chars)):
            return {"spilled": False, "stub": raw, "saved_chars": 0}
        stamp = timestamp(at)
        obs_id = "obs_" + hashlib.sha256(f"{session_id}|{tool_name}|{raw}".encode()).hexdigest()[:16]
        stub = _make_observation_stub(tool_name, raw, obs_id, metadata)
        n_bytes = len(raw.encode("utf-8", errors="ignore"))
        with self.connect(write=True) as db:
            db.execute(
                "INSERT OR REPLACE INTO observations(id,session_id,tool_name,stub,content,content_bytes,metadata,at) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (obs_id, session_id, tool_name, stub, raw, n_bytes, json.dumps(metadata or {}, ensure_ascii=False), stamp),
            )
            db.execute(
                "DELETE FROM observations WHERE id IN ("
                "SELECT id FROM observations ORDER BY at DESC LIMIT -1 OFFSET 5000)"
            )
        return {
            "spilled": True,
            "obs_id": obs_id,
            "handle": f"obs://{obs_id}",
            "stub": stub,
            "original_chars": len(raw),
            "stub_chars": len(stub),
            "saved_chars": max(0, len(raw) - len(stub)),
        }

    def expand_observation(self, obs_id, *, query="", offset=0, limit=4000):
        """Losslessly expand a spilled observation handle (full, sliced, or query-focused)."""
        clean = str(obs_id or "").removeprefix("obs://").strip()
        with self.connect() as db:
            row = db.execute("SELECT * FROM observations WHERE id=?", (clean,)).fetchone()
        if row is None:
            raise KeyError(f"Observation not found: {clean}")
        full = row["content"]
        start = max(0, int(offset))
        size = max(1, int(limit))
        excerpt = full
        if query and query.strip():
            terms = [t.casefold() for t in re.split(r"[\s,，。;；]+", query.strip()) if len(t) >= 2]
            lines = full.splitlines()
            matched = set()
            for idx, ln in enumerate(lines):
                low = ln.casefold()
                if any(t in low for t in terms):
                    for w in range(max(0, idx - 2), min(len(lines), idx + 3)):
                        matched.add(w)
            if matched:
                excerpt = "\n".join(f"L{i+1}: {lines[i]}" for i in sorted(matched))
        content = excerpt[start : start + size]
        truncated = start + len(content) < len(excerpt)
        return {
            "obs_id": clean,
            "handle": f"obs://{clean}",
            "session_id": row["session_id"],
            "tool_name": row["tool_name"],
            "total_chars": len(full),
            "truncated": truncated,
            "next_offset": start + len(content) if truncated else None,
            "content": content,
            "metadata": json.loads(row["metadata"] or "{}"),
        }

    def history(self, uid, *, as_of=None, db=None):
        if db is None:
            with self.read_snapshot() as conn:
                return self.history(uid, as_of=as_of, db=conn)
        root = self.get(uid, db)
        while root["parent"]:
            root = self.get(root["parent"], db)
        select = self.select_at(as_of)
        rows = db.execute(select + " WHERE n.id=?", (root["id"],)).fetchall()
        nodes = [annotate(row) for row in rows]
        for parent in nodes:
            children = db.execute(select + " WHERE n.parent=?", (parent["id"],))
            nodes.extend(annotate(row) for row in children)
        return sorted(nodes, key=lambda r: (r["at"], r["id"]))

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
        receipts=None,
        spark_receipts=None,
        action=None,
    ):
        from .preflight import action_digest
        from .spark import owner_handles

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
        dependency_ids = [_receipt_id(value) for value in _receipt_values([] if receipts is None else receipts)]
        if None in dependency_ids:
            raise ValueError("Checkpoint dependencies must be memory receipts")
        dependencies = [f"ev://{uid}" for uid in dict.fromkeys(dependency_ids)]
        stamp = timestamp(at)
        identity = [topic.strip(), goal.strip(), (next_step or "").strip(), rej, oq, (source or "").strip(), stamp]
        if dependencies:
            identity.append(dependencies)
        remote = owner_handles([] if spark_receipts is None else spark_receipts)
        if action is not None and not (dependencies or remote):
            raise ValueError("Bind at least one memory receipt before attaching an action")
        digest = action_digest(action) if action is not None else ""
        if remote or digest:
            identity.append({"spark_receipts": remote, "action_digest": digest})
        uid = hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode()).hexdigest()[:32]
        with self.connect(write=True) as db:
            db.execute(
                "INSERT OR IGNORE INTO checkpoints(id,topic,goal,next_step,rejected,open_questions,source,at,"
                "receipts,spark_receipts,action_digest) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (
                    uid,
                    topic.strip(),
                    goal.strip(),
                    (next_step or "").strip(),
                    json.dumps(rej, ensure_ascii=False),
                    json.dumps(oq, ensure_ascii=False),
                    (source or "").strip(),
                    stamp,
                    json.dumps(dependencies),
                    json.dumps(remote),
                    digest,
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
            "receipts": json.loads(row["receipts"]),
            "spark_receipts": json.loads(row["spark_receipts"]),
            "action_digest": row["action_digest"],
        }

    def latest_checkpoint(self, topic=None, *, as_of=None):
        sql = "SELECT * FROM checkpoints WHERE at<=?"
        args = [timestamp(as_of)]
        if topic and topic.strip():
            sql += " AND lower(topic)=lower(?)"
            args.append(topic.strip())
        with self.connect() as db:
            row = db.execute(sql + " ORDER BY at DESC, rowid DESC LIMIT 1", args).fetchone()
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
                    self.select_at(as_of)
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
            for node in self.history(item["id"], db=db):
                db.execute("DELETE FROM conflicts WHERE from_note=? OR to_note=?", (node["id"], node["id"]))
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
        if not history:
            t = timestamp(moment)
            terms.extend(
                [
                    "n.at<=?",
                    "COALESCE(n.status,'current') NOT IN ('reverted','superseded')",
                    "NOT EXISTS (SELECT 1 FROM " + ("dated" if moment is not None else "notes")
                    + " c WHERE c.parent=n.id AND c.at<=? AND c.status!='reverted')",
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
            table = "dated" if as_of is not None else "notes"
            where += f" AND (n.parent IS NOT NULL OR EXISTS (SELECT 1 FROM {table} c WHERE c.parent=n.id))"
        if engine is not None and (query.strip() or picture is not None):
            engine.sync(self)
        if picture is not None:
            _, _, fingerprint = image_info(picture)
            where += " AND n.image IS NOT NULL"
        with self.read_snapshot() as db:
            if not query.strip() and picture is None:
                return [
                    annotate(r)
                    for r in db.execute(
                        self.select_at(as_of)
                        + " WHERE "
                        + where
                        + " ORDER BY n.at DESC,n.id LIMIT ? OFFSET ?",
                        [*args, limit, offset],
                    )
                ]
            if picture is not None and engine is None:
                rows = db.execute(
                    self.select_at(as_of).replace("n.*,", "a.fingerprint,n.*,")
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
                    self.select_at(as_of)
                    + self.lex_join(as_of)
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
                self.select_at(as_of),
                where,
                args,
                lexical,
                query,
                picture,
                limit + offset,
                allow_low_confidence=allow_low_confidence,
            )[offset:]
