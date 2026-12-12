"""Conservative checks for near-identical instructions with different qualifiers."""

import re
import unicodedata

from .store import _QUERY_STOPWORDS, tokens

# Except for durations, require the remaining words to match after removing these cues.
# A single "not" elsewhere in a long handoff says nothing about this decision.
_BOUNDARY = re.compile(r"[;!?。\n]+|\.(?!\d)| (?:and|but) ")
_NEGATION = re.compile(r"\b(?:do not|don't|never|not)\b|禁止|不得|严禁|不要|不许")
_LIMIT = re.compile(r"\b(?:at least|at most)\b|至少|最多")
_UNIT = re.compile(
    r"(?<=\d)[ -]?(?:milliseconds?\b|seconds?\b|minutes?\b|hours?\b|days?\b|weeks?\b"
    r"|months?\b|years?\b|毫秒|秒|分钟|小时|天|周|个月|年)"
)
_DURATION = re.compile(r"(?<![a-z0-9.:+-])(\d+(?:\.\d+)?)(" + _UNIT.pattern + r")")
_COMMON = _QUERY_STOPWORDS | {
    "keep",
    "after",
    "before",
    "every",
    "retain",
    "delete",
    "remove",
    "保留",
    "保存",
    "删除",
    "清除",
    "清理",
    "移除",
    "每隔",
}
_FREQUENCY = re.compile(r"\b(?:daily|weekly|monthly|yearly)\b|每天|每周|每月|每年")
_EXCEPTION = re.compile(r" (?:except|unless|excluding)\b|,[^,]+除外$")


def _signature(clause):
    cues = {}
    exception = _EXCEPTION.search(clause)
    if exception:
        cues["exception"] = clause[exception.start() :].strip()
        clause = clause[: exception.start()]
    clause, count = _NEGATION.subn(" ", clause)
    if count > 1:
        return None, {}  # No attempt to interpret double negation.
    if count:
        cues["negation"] = True
    for label, pattern in (
        ("limit", _LIMIT),
        ("unit", _UNIT),
        ("frequency", _FREQUENCY),
    ):
        matches = pattern.findall(clause)
        if matches:
            cues[label] = tuple(
                value.strip(" -").removesuffix("s") for value in matches
            )
            clause = pattern.sub(" ", clause)
    return " ".join(clause.strip(" ,").split()), cues


def clause_index(text):
    """Index only local wording. Do not store the summary or return it in diagnostics."""
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    text = re.sub(r"[^\S\n]+", " ", text)
    text = text.replace("**", "").replace("`", "")
    index, durations = {}, {}
    for clause in _BOUNDARY.split(text):
        key, cues = _signature(clause.strip())
        if key:
            index.setdefault(key, []).append(cues)
        # An explicit duration can survive a change in verb or word order.
        # Require a shared subject word and a single duration in each clause.
        matches = _DURATION.findall(clause)
        if len(matches) == 1:
            number, unit = matches[0]
            words = {
                w for w in tokens(_DURATION.sub(" ", clause)) if len(w) > 1
            } - _COMMON
            for word in words:
                durations.setdefault((number, word), set()).add(
                    unit.strip(" -").removesuffix("s")
                )
    return index, durations


def changed_qualifiers(quote, summary_index):
    """Return hints for human review, never a replacement decision."""
    findings = set()
    clauses, durations = clause_index(quote)
    summary_clauses, summary_durations = summary_index
    for pair, units in durations.items():
        candidates = summary_durations.get(pair)
        if candidates and units.isdisjoint(candidates):
            findings.add("unit")
    for key, originals in clauses.items():
        if len(originals) != 1:
            continue
        original = originals[0]
        for current in summary_clauses.get(key, ()):
            for cue in original.keys() | current.keys():
                if original.get(cue) != current.get(cue):
                    findings.add(cue)
    return sorted(findings)
