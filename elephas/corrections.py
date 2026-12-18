"""Source-bound, revocable cues for reviewing individual claims.

The index is advisory. It cannot change a receipt, approve an action or hide an
observation. Only owner words re-read from the original source can be quoted.
"""

import hashlib
import json
import re
import time
import unicodedata
from collections import defaultdict

from . import spark
from .retention import is_injected_prompt, is_private
from .store import _QUERY_STOPWORDS, ID_RE, tokens

# Created on the first explicit write. Old and read-only notebooks need no migration.
_SCHEMA = """CREATE TABLE IF NOT EXISTS corrections(
    receipt TEXT PRIMARY KEY,
    note TEXT UNIQUE REFERENCES notes(id) ON DELETE CASCADE,
    origin TEXT NOT NULL UNIQUE,
    subject TEXT NOT NULL,
    action TEXT NOT NULL,
    features TEXT NOT NULL,
    quote_hash TEXT NOT NULL,
    scope_source TEXT NOT NULL,
    observed REAL NOT NULL,
    aliases TEXT NOT NULL DEFAULT '{}'
)"""
# Treat markers conservatively, including placeholders left by upstream redaction.
_SENSITIVE = re.compile(
    r"password|passphrase|passwd|密码|口令|凭据|私钥|密钥|令牌|验证码|授权码|访问码|"
    r"\b(?:pin|pwd|secret|token|bearer|cookie|authorization|credential|private[ _-]?key|api[ _-]?key)\b|"
    r"(?:api|access|refresh|auth|session|bot)[ _-]?(?:key|secret|token)|"
    r"-----BEGIN |REDACTED|https?://\S+|[a-z0-9_+/=-]{32,}|sk-[a-z0-9_-]{12,}",
    re.I,
)
_REPORTED = re.compile(
    r"(?:别人|朋友|同事|对方|他|她|他们|文档|帖子)(?:的意思是|说|表示|要求|觉得|告诉我)|"
    r"转述|翻译|假设|假如|举例|仅这次|只限这次|这次先|临时试|"
    r"\b(?:suppose|hypothetically|translate|for example|just this once|they said|he said|she said)\b",
    re.I,
)
_ANCHOR = re.compile(
    r"[\w\u3400-\u9fff][\w\u3400-\u9fff .+/:-]{0,62}[\w\u3400-\u9fff]", re.UNICODE
)
_MAX_BATCH = 24
_MAX_HITS = 50
_PENDING = re.compile(r"pending://[a-f0-9]{32}")
_PENDING_AGE = 30 * 86400
_BOUNDARY = re.compile(r"[\n；;!?！？。]|(?<!\d)\.(?:\s|$)")
_CLAUSE = re.compile(
    r"[,，|\t]| {2,}|\b(?:while|whereas|but)\b|(?:同时|然而|但|而是)", re.I
)
_COORDINATED = re.compile(r"、|(?:和|与|以及)|\b(?:and|or)\b", re.I)
_COMPOUND = re.compile(r"[a-z0-9]+(?:[_.-]+[a-z0-9]+)+")


def _norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def safe_text(value, limit=2400):
    return (
        isinstance(value, str)
        and 0 < len(value) <= limit
        and bool(value.strip())
        and not _SENSITIVE.search(unicodedata.normalize("NFKC", value))
        and not is_private(value)
        and not any(is_injected_prompt(line) for line in value.splitlines())
        and all(ord(c) >= 32 or c in "\t\r\n" for c in value)
    )


def _anchor(value):
    if not safe_text(value, 64) or not _ANCHOR.fullmatch(value.strip()):
        raise ValueError("Expected a short, non-sensitive subject and action")
    result = _norm(value)
    if result in _QUERY_STOPWORDS or result.isnumeric():
        raise ValueError("Choose a distinctive subject and action")
    return result


def contains(text, anchor):
    """Respect ASCII word boundaries, including adjacent CJK and identifier pieces."""
    anchor = _norm(anchor)
    if not anchor:
        return False
    left = r"(?<![a-z0-9])" if anchor[0].isascii() else ""
    right = r"(?![a-z0-9])" if anchor[-1].isascii() else ""
    return bool(re.search(left + re.escape(anchor) + right, _norm(text)))


def _mentions(text, name):
    """Require the whole identifier at recall, including unobserved suffixes."""
    left = r"(?<![a-z0-9_.-])" if name[0].isascii() else ""
    right = r"(?![a-z0-9_-]|\.[a-z0-9_.-])" if name[-1].isascii() else ""
    return bool(re.search(left + re.escape(name) + right, _norm(text)))


def _features(text, subject, action):
    # Split mixed scripts before tokenizing. A digest is a search key, not an
    # anonymization guarantee. Check retention *before* deriving these keys.
    text = re.sub(r"([a-z0-9]+)", r" \1 ", _norm(text))
    ignore = set(tokens(subject + " " + action)) | _QUERY_STOPWORDS
    return {
        _digest(term)[:24]
        for term in tokens(text)[:512]
        if len(term) >= 2 and term not in ignore and not term.isnumeric()
    }


def _aliases(subject, quote, prior):
    """Never transfer a known prefix to an unseen project. Compound names are tentative."""
    out = {}
    if subject.isascii():
        related = {
            name
            for name in _COMPOUND.findall(_norm(prior))
            if name != subject and len(name) <= 48 and contains(name, subject)
        }
        if len(related) == 1:
            out[related.pop()] = "context"
    pattern = re.compile(re.escape(subject) + r"\s*\(([a-z][a-z0-9_-]{1,31})\)")
    for source, words in (("context", prior), ("owner", quote)):
        for match in pattern.finditer(_norm(words)):
            alias = match[1]
            if alias != subject and alias not in _QUERY_STOPWORDS:
                out[alias] = source
    return json.dumps(out, sort_keys=True)


def _uid(value):
    if isinstance(value, str):
        raw = value.removeprefix("ev://")
        if ID_RE.fullmatch(raw) or spark._spark_receipt_id(raw) == raw:
            return raw
    raise ValueError("Expected a local or Spark owner receipt")


def _sources(book, ids, base):
    """Fetch outside write transactions. Read only active, source-bound owner words."""
    remote = [
        uid for uid in ids if not ID_RE.fullmatch(uid) and not _PENDING.fullmatch(uid)
    ]
    result = {}
    if remote and base:
        for start in range(0, len(remote), _MAX_HITS):
            result.update(
                spark.correction_sources(base, remote[start : start + _MAX_HITS])
            )
    for uid in ids:
        if not ID_RE.fullmatch(uid):
            continue
        try:
            row = book.get(uid)
        except KeyError:
            continue
        status = row["status"]
        if status == "current" and row["conflict_status"] == "contested":
            status = "contested"
        if row["at"] > time.time():
            status = "not_yet_recorded"
        if row["role"] != "owner" or row["context"].strip() != row["quote"].strip():
            status = "unverified"
        result[uid] = dict(
            status=status, quote=row["quote"], source=row["source"], at=row["at"]
        )
    return result


def _eligible(src, expected=None):
    quote = src.get("quote")
    return (
        src.get("status") in ("current", "contested")
        and safe_text(quote, 1200)
        and not _REPORTED.search(quote)
        and (expected is None or _digest(quote) == expected)
    )


def learn(book, *, receipt, quote, subject, action, prior, spark_url=None):
    """Bind one earlier mistaken claim to one complete owner correction, idempotently."""
    uid = _uid(receipt)
    subject, action = _anchor(subject), _anchor(action)
    if subject == action or not safe_text(quote, 1200) or not safe_text(prior):
        raise ValueError("Ineligible correction input")
    if not contains(prior, subject) or not contains(prior, action):
        raise ValueError(
            "The selected earlier claim must name the same subject and action"
        )
    src = _sources(book, [uid], spark_url).get(uid, {})
    if not _eligible(src) or quote != src["quote"]:
        raise ValueError("A complete, source-bound owner correction is required")
    scope_source = "owner"
    if not (_mentions(quote, subject) and _mentions(quote, action)):
        if src.get("context") != "Assistant: " + prior:
            raise ValueError("Implicit scope requires the bound, exact preceding claim")
        scope_source = "context"
    note = uid if ID_RE.fullmatch(uid) else None
    # A source and its observation time describe an event, irrespective of a
    # different title, summary, transport retry or number of retrieved copies.
    origin = _digest(json.dumps([src["source"], src["at"]], ensure_ascii=False))
    features = json.dumps(sorted(_features(prior, subject, action)))
    data = (
        uid,
        note,
        origin,
        subject,
        action,
        features,
        _digest(quote),
        scope_source,
        src["at"],
        _aliases(subject, quote, prior),
    )
    with book.connect(write=True) as db:
        db.execute(_SCHEMA)
        if note:
            row = book.get(note, db)
            if (
                row["status"] != "current"
                or row["role"] != "owner"
                or row["quote"] != quote
            ):
                raise ValueError("The correction changed during capture")
        old = db.execute(
            "SELECT * FROM corrections WHERE receipt=? OR origin=?", (uid, origin)
        ).fetchone()
        if old is not None and tuple(old) != data:
            raise ValueError(
                "This event is already bound. Withdraw it before changing scope"
            )
        if old is None:
            db.execute("INSERT INTO corrections VALUES(?,?,?,?,?,?,?,?,?,?)", data)
        db.execute(
            "DELETE FROM corrections WHERE scope_source='pending' "
            "AND subject=? AND action=? AND quote_hash=?",
            (subject, action, _digest(quote)),
        )
    return {
        "event": "ev://" + uid,
        "created": old is None,
        "status": src["status"],
        "scope_source": scope_source,
        "advisory_only": True,
    }


def _exists(db):
    return db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='corrections'"
    ).fetchone()


def stage(book, *, event, observed, proposal):
    """Keep only a scoped question for an unreceipted, double-checked proposal.

    event is the trusted host's opaque source-event digest. The host is
    responsible for respecting later session exclusions and withdrawing it.
    """
    if not isinstance(event, str) or not re.fullmatch("[a-f0-9]{64}", event):
        raise ValueError("Expected a source event digest")
    if (
        type(observed) not in (int, float)
        or not time.time() - _PENDING_AGE < observed <= time.time()
    ):
        raise ValueError("Expected a recent event")
    if not isinstance(proposal, dict):
        raise ValueError("Expected a reviewed proposal")
    subject, action = _anchor(proposal.get("subject")), _anchor(proposal.get("action"))
    prior, quote = proposal.get("prior"), proposal.get("quote")
    if (
        not safe_text(prior, 560)
        or not safe_text(quote, 600)
        or _REPORTED.search(quote)
        or subject == action
        or not all(contains(prior, term) for term in (subject, action))
    ):
        raise ValueError("Ineligible proposal")
    uid = "pending://" + event[:32]
    features = json.dumps(sorted(_features(prior, subject, action)))
    with book.connect(write=True) as db:
        db.execute(_SCHEMA)
        db.execute(
            "DELETE FROM corrections WHERE scope_source='pending' AND observed<=?",
            (time.time() - _PENDING_AGE,),
        )
        existing = db.execute(
            "SELECT receipt FROM corrections WHERE subject=? AND action=? "
            "AND quote_hash=? AND scope_source!='pending'",
            (subject, action, _digest(quote)),
        )
        if existing.fetchone():
            return {"event": None, "created": False, "status": "already_bound"}
        inserted = db.execute(
            "INSERT OR IGNORE INTO corrections VALUES(?,?,?,?,?,?,?,?,?,?)",
            (
                uid,
                None,
                event,
                subject,
                action,
                features,
                _digest(quote),
                "pending",
                observed,
                "{}",
            ),
        )
    return {
        "event": uid,
        "created": bool(inserted.rowcount),
        "status": "pending",
        "advisory_only": True,
    }


def withdraw(book, receipt):
    """Erase derived keys without modifying the evidence or any other event."""
    uid = (
        receipt
        if isinstance(receipt, str) and _PENDING.fullmatch(receipt)
        else _uid(receipt)
    )
    with book.connect(write=True) as db:
        removed = bool(
            _exists(db)
            and db.execute("DELETE FROM corrections WHERE receipt=?", (uid,)).rowcount
        )
    return {"removed": removed}


def _rows(book):
    with book.connect() as db:
        if not _exists(db):
            return []
        rows = db.execute(
            "SELECT * FROM corrections WHERE scope_source!='pending' OR observed>? "
            "ORDER BY observed DESC,receipt",
            (time.time() - _PENDING_AGE,),
        ).fetchall()
        return [
            dict(
                row,
                features=set(json.loads(row["features"])),
                aliases=json.loads(row["aliases"]),
            )
            for row in rows
        ]


def known_split(book, phrase, *, before, spark_url=None):
    """Recover a unique earlier segmentation grounded in current owner evidence.

    Only the boundary of an exact phrase is reusable. The new turn has to
    supply its own condition, attribution and source evidence.
    """
    phrase = _anchor(phrase)
    if type(before) not in (float, int) or not 0 < before <= time.time():
        return None
    with book.read_snapshot():
        matching = [
            r
            for r in _rows(book)
            if r["scope_source"] == "owner"
            and r["observed"] < before
            and phrase in (r["subject"] + r["action"], r["subject"] + " " + r["action"])
        ]
        if not matching or len(matching) > _MAX_HITS:
            return None
        sources = _sources(book, [r["receipt"] for r in matching], spark_url)
    scopes = set()
    for row in matching:
        source = sources.get(row["receipt"], {})
        if source.get("status") != "current" or not _eligible(
            source, row["quote_hash"]
        ):
            continue
        scopes.add((row["subject"], row["action"]))
    return next(iter(scopes)) if len(scopes) == 1 else None


def _claim(item):
    fields = {
        "text",
        "subject",
        "action",
        "impact",
        "prerequisite_met",
        "direct_evidence",
        "draft",
    }
    if (
        not isinstance(item, dict)
        or not set(item) <= fields
        or not safe_text(item.get("text"), 4000)
    ):
        raise ValueError("Expected a single eligible claim")
    for name in ("impact", "prerequisite_met", "direct_evidence"):
        if name in item and type(item[name]) is not bool:
            raise ValueError("Evidence flags must be booleans")
    if "draft" in item and not safe_text(item["draft"], 4000):
        raise ValueError("Ineligible draft")
    result = dict(item)
    for name in ("subject", "action"):
        if name in result:
            result[name] = _anchor(result[name])
    return result


def _single_scope(part, name, action):
    if not (_mentions(part, name) and _mentions(part, action)):
        return False
    before, _, after = _norm(part).partition(name)
    body = before + " " + after
    if _COORDINATED.search(body.replace(action, " ")):
        return False
    # Another identifier before a CJK operation can be its real subject even
    # when compact tables or chat clients have stripped the field separator.
    prefix = (before if action in before else after).partition(action)[0]
    if not action.isascii() and re.search(r"[a-z][a-z0-9_.-]+", prefix):
        return False
    return True


def _candidate(item, row):
    subject, action = row["subject"], row["action"]
    names = [subject, *row["aliases"]]
    if (
        item.get("subject", subject) not in names
        or item.get("action", action) != action
    ):
        return None
    name = next((n for n in names if _mentions(item["text"], n)), None)
    if not name:
        return None
    if item.get("action") == action and not contains(item["text"], action):
        return dict(row, matched_name=name)
    # A name in one clause and an action in a different one may refer to two
    # distinct services. Withhold evidence unless attribution is checked.
    ambiguous = False
    for sentence in _BOUNDARY.split(item["text"]):
        if not (_mentions(sentence, name) and _mentions(sentence, action)):
            continue
        for part in _CLAUSE.split(sentence):
            if _single_scope(part, name, action):
                return dict(row, matched_name=name)
        ambiguous = True
    return dict(row, matched_name=name, ambiguous=True) if ambiguous else None


def _overlap(features, cue):
    common = len(features & cue)
    return common >= 2 and common / max(1, min(len(features), len(cue))) >= 0.25


def _validated_pair(first, second):
    return (
        first["observed"] != second["observed"]
        and first["origin"] != second["origin"]
        and first["quote_hash"] != second["quote_hash"]
        and first["features"] != second["features"]
        and _overlap(first["features"], second["features"])
    )


def _candidates(item, rows):
    """Use the exact action first. Without it, require two independent examples."""
    exact = [match for row in rows if (match := _candidate(item, row))]
    if exact or "action" in item:
        return exact
    matched = defaultdict(list)
    for row in rows:
        subject, action = row["subject"], row["action"]
        if (
            row["scope_source"] != "owner"
            or item.get("subject", subject) != subject
            or not _mentions(item["text"], subject)
            or contains(item["text"], action)
        ):
            continue
        if _overlap(_features(item["text"], subject, action), row["features"]):
            matched[subject, action].append(row)
    if len(matched) != 1:
        return []
    examples = next(iter(matched.values()))
    if len(examples) < 2:
        return []
    return [dict(row, inferred=True) for row in examples]


def _suggest_scope(candidates, sources):
    """Never return owner words on a symptom-only match. Recompute after every withdrawal."""
    current = []
    for row in candidates:
        src = sources.get(row["receipt"], {})
        if src.get("status") != "current" or not _eligible(src, row["quote_hash"]):
            continue
        if any(_validated_pair(row, old) for old in current):
            return {"subject": row["subject"], "action": row["action"]}
        current.append(row)
    return None


def _assess(item, candidates, sources, judge=None):
    hits, unavailable, disputed, pending, alias_check = [], False, False, [], False
    suggestion = None
    ambiguous = any(row.get("ambiguous") for row in candidates)
    if ambiguous:
        names = {(r["matched_name"], r["action"]) for r in candidates}
        if judge and len(names) == 1:
            from .capture import check_attribution

            name, action = next(iter(names))
            ambiguous = not check_attribution(item["text"], name, action, judge)
        if ambiguous:
            candidates = []
    if candidates and candidates[0].get("inferred"):
        suggestion = _suggest_scope(candidates, sources)
        candidates = []
    for row in candidates:
        if row["scope_source"] == "pending":
            if contains(item["text"], row["action"]) and _overlap(
                _features(item["text"], row["subject"], row["action"]), row["features"]
            ):
                pending.append(row["receipt"])
            continue
        src = sources.get(row["receipt"], {})
        if not _eligible(src, row["quote_hash"]):
            unavailable = True
            continue
        subject, action = row["subject"], row["action"]
        familiar = _overlap(_features(item["text"], subject, action), row["features"])
        # A host may supply an action separately from the symptoms, but the
        # claim must then match a learned cue; a bare subject is insufficient.
        if not contains(item["text"], action) and not familiar:
            continue
        disputed |= src["status"] == "contested"
        scope_source = row["scope_source"]
        alias = row["matched_name"]
        if alias != subject:
            scope_source = row["aliases"][alias] + "_alias"
            alias_check |= scope_source == "context_alias"
        hits.append(
            {
                "receipt": "ev://" + row["receipt"],
                "quote": src["quote"],
                "status": src["status"],
                "scope_source": scope_source,
                "subject": subject,
                "action": action,
                "cue_match": familiar,
                **(
                    {"disputed_with": src["disputed_with"]}
                    if src.get("disputed_with")
                    else {}
                ),
            }
        )
    # Never mix multiple scopes or let a familiar symptom overrule actual impact.
    scopes = {(h["subject"], h["action"]) for h in hits}
    if len(scopes) > 1:
        hits = []
    signals = {}
    if (
        judge
        and len(scopes) <= 1
        and not any(
            item.get(key) for key in ("impact", "direct_evidence", "prerequisite_met")
        )
    ):
        from .capture import assess

        signals = assess(item["text"], hits[:5], judge)
    if item.get("impact") or signals.get("impact"):
        decision = "preserve_incident"
    elif (
        item.get("direct_evidence")
        or item.get("prerequisite_met")
        or signals.get("direct_evidence")
        or signals.get("prerequisite_met")
    ):
        decision = "investigate"
    elif ambiguous or len(scopes) > 1:
        decision = "split_claim"
    elif disputed:
        decision = "resolve_conflict"
    elif unavailable:
        decision = "evidence_unavailable"
    elif suggestion or alias_check or (hits and signals.get("uncertain")):
        decision = "verify_scope"
    elif hits:
        decision = "check_prerequisite"
    elif pending:
        decision = "confirm_with_owner"
    else:
        decision = "no_match"
    hits.sort(key=lambda hit: hit["cue_match"], reverse=True)
    result = {"decision": decision, "evidence": hits[:5], "preserve_observations": True}
    if suggestion and decision == "verify_scope":
        result["suggested_scope"] = suggestion
    if decision == "confirm_with_owner":
        result["pending"] = pending[:5]
    if "draft" in item and hits:
        # A mechanical coverage check only. Even a literal quote can be misused.
        result["draft_check"] = (
            "quoted"
            if all(h["quote"] in item["draft"] for h in hits)
            else "review_missing_quote"
        )
        if judge and decision in {
            "resolve_conflict",
            "check_prerequisite",
            "verify_scope",
        }:
            from .capture import audit_draft

            result["usage"] = audit_draft(item["draft"], hits[:5], judge)
    return result


def review(book, claims, *, spark_url=None, judge=None):
    """Check a batch in a single snapshot. Only matching receipt IDs go to Spark."""
    if not isinstance(claims, list) or not 1 <= len(claims) <= _MAX_BATCH:
        raise ValueError(f"Provide 1 to {_MAX_BATCH} claims")
    items = [_claim(item) for item in claims]
    with book.read_snapshot():
        rows = _rows(book)
        groups = [_candidates(item, rows) for item in items]
        ids = list(dict.fromkeys(r["receipt"] for group in groups for r in group))
        sources = _sources(book, ids, spark_url)
    results = [
        _assess(item, group, sources, judge) for item, group in zip(items, groups)
    ]
    return {"advisory_only": True, "items": results}


def review_lines(book, text, *, spark_url=None):
    """A bounded, read-only host hook. Only forward matches, never unrelated lines."""
    if not isinstance(text, str) or not text or len(text) > 131072 or is_private(text):
        return []
    with book.read_snapshot():
        rows = _rows(book)
        if not rows:
            return []
        selected = []
        seen = set()
        for line in text.splitlines():
            if not safe_text(line, 4000):
                continue
            item = {"text": line}
            candidates = _candidates(item, rows)
            matches = {r["receipt"] for r in candidates}
            if matches - seen:
                selected.append(item)
                # An ambiguous line must not consume a more precise later hit.
                if not any(r.get("ambiguous") for r in candidates):
                    seen.update(matches)
            if len(selected) == _MAX_BATCH or len(seen) == len(rows):
                break
        if not selected:
            return []
        return [
            r
            for r in review(book, selected, spark_url=spark_url)["items"]
            if r["decision"] != "no_match"
        ]


def _regressions(rows, sources):
    """Exercise each live cue in isolation. No generated case becomes a memory or a label."""
    tested = disputed = checks = 0
    failures = defaultdict(int)
    for row in rows:
        uid = row["receipt"]
        source = sources.get(uid, {})
        if not _eligible(source, row["quote_hash"]):
            continue
        tested += 1
        disputed += source["status"] == "contested"
        expected = (
            "resolve_conflict"
            if source["status"] == "contested"
            else "check_prerequisite"
        )
        subject, action = row["subject"], row["action"]
        different = "probe" + _digest(uid)[:12]
        claim = {"text": f"{subject} {action}"}
        cases = (
            ("scope", claim, expected, True),
            (
                "other_subject",
                {"text": f"{different} {action}", "subject": different},
                "no_match",
                False,
            ),
            (
                "other_action",
                {"text": f"{subject} {different}", "action": different},
                "no_match",
                False,
            ),
            ("step_done", dict(claim, prerequisite_met=True), "investigate", True),
            ("new_evidence", dict(claim, direct_evidence=True), "investigate", True),
            (
                "interruption",
                dict(claim, impact=True, prerequisite_met=True),
                "preserve_incident",
                True,
            ),
            ("revision", claim, "evidence_unavailable", False),
        )
        for name, item, decision, visible in cases:
            snapshot = (
                {uid: dict(source, status="superseded")}
                if name == "revision"
                else sources
            )
            result = _assess(item, _candidates(item, [row]), snapshot)
            quotes = [entry["quote"] for entry in result["evidence"]]
            checks += 1
            if (
                result["decision"] != decision
                or not result["preserve_observations"]
                or quotes != ([source["quote"]] if visible else [])
            ):
                failures[name] += 1
    return {
        "tested_events": tested,
        "disputed_events": disputed,
        "checks": checks,
        "passed": checks - sum(failures.values()),
        "failures": dict(failures),
    }


def replay(book, *, spark_url=None):
    """Separate synthetic guard checks from strictly earlier independent cue matches."""
    with book.read_snapshot():
        rows = _rows(book)
        sources = _sources(book, [r["receipt"] for r in rows], spark_url)
    usable = [
        r
        for r in rows
        if r["scope_source"] == "owner"
        and _eligible(sources.get(r["receipt"], {}), r["quote_hash"])
        and sources[r["receipt"]]["status"] == "current"
    ]
    past = defaultdict(list)
    held_out = hits = repeats = 0
    for row in reversed(usable):
        scope = (row["subject"], row["action"])
        earlier = [old for old in past[scope] if old["observed"] < row["observed"]]
        if any(
            old["features"] == row["features"] or old["quote_hash"] == row["quote_hash"]
            for old in earlier
        ):
            repeats += 1
            continue
        if earlier:
            held_out += 1
            hits += any(_validated_pair(row, old) for old in earlier)
        past[scope].append(row)
    return {
        "events": len(rows),
        "current": len(usable),
        "withheld": len(rows) - len(usable),
        "pending": sum(r["scope_source"] == "pending" for r in rows),
        "repeated_cues": repeats,
        "later_cases": held_out,
        "earlier_cue_hits": hits,
        "synthetic_checks": _regressions(rows, sources),
        "advisory_only": True,
    }
