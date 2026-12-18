"""Conservative checks for near-identical instructions with different qualifiers or actions."""

import re
import unicodedata

from .store import _QUERY_STOPWORDS, tokens

# Except for durations, require the remaining words to match after removing these cues.
# A single "not" elsewhere in a long handoff says nothing about this decision.
_BOUNDARY = re.compile(r"[;!?。\n]+|\.(?!\d)| (?:and|but) ")
_BULLET = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s+")
_LEADING_FILLER = re.compile(r"^(?:please|always|must|should)\s+")
_LEAD_NEG_MODAL = re.compile(
    r"^(?:(?:do|does|did|must|should|will|would|can)\s+not|cannot|"
    r"(?:don|doesn|didn|mustn|shouldn|won|wouldn|can)'t)\b"
)
_MID_CANNOT = re.compile(r"\b(?:cannot|can't)\b")
_ZH_NEGATION = r"禁止|不得(?!已)|严禁|不要|不许|不再|不可以?|不能|不准|请勿|切勿"
_NEGATION = re.compile(
    r"\b(?:(?:do|does|did)\s+not|(?:don|doesn|didn|mustn|shouldn|won|wouldn)'t|"
    r"never|no\s+longer|not)\b|" + _ZH_NEGATION + r"|(?<![\u4e00-\u9fff])[勿别]"
)
_IMPLICIT_NEG_EN = re.compile(
    r"^(?:avoid|stop|cease|refrain\s+from)\s+(?=[a-z]{3,}ing\b)"
)
_LIMIT = re.compile(r"\b(?:at least|at most)\b|至少|最多")
_UNIT = re.compile(
    r"(?<=\d)[ -]?(?:milliseconds?\b|seconds?\b|minutes?\b|hours?\b|days?\b|weeks?\b"
    r"|months?\b|years?\b|毫秒|秒|分钟|小时|天|周|个月|年)"
)
_DURATION = re.compile(
    r"(?:(?<![a-z0-9.:+-])|(?<=[a-z\u4e00-\u9fff]:))(\d+(?:\.\d+)?)("
    + _UNIT.pattern + r")"
)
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
_ARTICLES = re.compile(r"\b(?:the|an|a)\s+")

# Group action verbs by operational effect so same-group rewrites stay quiet
# (delete -> remove, archive -> store) while cross-group flips (archive -> delete,
# send -> skip) and unmapped verb substitutions on the same object go to needs_review.
_EN_ACTION_GROUPS = {
    "retain": ("keep", "retain", "store", "archive", "preserve", "save", "persist"),
    "delete": (
        "delete",
        "remove",
        "purge",
        "erase",
        "drop",
        "clear",
        "discard",
        "wipe",
        "prune",
        "expunge",
    ),
    "enable": (
        "enable",
        "allow",
        "permit",
        "activate",
        "accept",
        "approve",
        "start",
        "open",
        "unblock",
        "grant",
    ),
    "disable": (
        "disable",
        "forbid",
        "prohibit",
        "disallow",
        "block",
        "deny",
        "reject",
        "ban",
        "stop",
        "halt",
        "pause",
        "suspend",
        "cancel",
        "revoke",
        "close",
        "suppress",
        "mute",
    ),
    "emit": (
        "send",
        "publish",
        "share",
        "upload",
        "deliver",
        "email",
        "emit",
        "export",
        "forward",
        "notify",
        "submit",
        "include",
    ),
    "omit": ("skip", "omit", "withhold", "ignore", "exclude", "bypass"),
}
_ZH_ACTION_GROUPS = {
    "retain": ("保留", "保存", "归档", "留存", "存储", "存档"),
    "delete": ("删除", "移除", "清除", "清理", "擦除", "丢弃", "删掉", "清空", "剔除"),
    "enable": ("启用", "开启", "允许", "放行", "打开", "启动", "批准", "接受"),
    "disable": (
        "禁用",
        "关闭",
        "拒绝",
        "阻断",
        "拦截",
        "停用",
        "停止",
        "取消",
        "暂停",
        "屏蔽",
        "撤销",
    ),
    "emit": ("发送", "发布", "公开", "上传", "共享", "分享", "导出", "推送", "提交", "包含"),
    "omit": ("跳过", "忽略", "略过", "排除", "扣留"),
}
_IRREGULAR_FORMS = {
    "keep": ("kept",),
    "send": ("sent",),
    "withhold": ("withheld",),
    "forbid": ("forbade", "forbidden"),
}
_DOUBLED_CONSONANT = frozenset(
    {"drop", "skip", "stop", "ban", "omit", "emit", "permit", "submit"}
)


def _verb_forms(verb):
    out = {verb}
    if verb in _IRREGULAR_FORMS:
        out.update(_IRREGULAR_FORMS[verb])
    if verb.endswith("e"):
        out.update({verb + "s", verb + "d", verb[:-1] + "ing"})
    elif verb.endswith("y") and len(verb) > 2 and verb[-2] not in "aeiou":
        out.update({verb[:-1] + "ies", verb[:-1] + "ied", verb + "ing"})
    elif verb in _DOUBLED_CONSONANT:
        out.update({verb + "s", verb + verb[-1] + "ed", verb + verb[-1] + "ing"})
    elif verb.endswith(("sh", "ch", "ss", "x", "z", "o")):
        out.update({verb + "es", verb + "ed", verb + "ing"})
    elif verb == "cancel":
        out.update({"cancels", "canceled", "cancelled", "canceling", "cancelling"})
    else:
        out.update({verb + "s", verb + "ed", verb + "ing"})
    return out


_EN_VERB_TO_GROUP = {
    form: group
    for group, verbs in _EN_ACTION_GROUPS.items()
    for verb in verbs
    for form in _verb_forms(verb)
}
_ZH_VERB_TO_GROUP = {
    verb: group for group, verbs in _ZH_ACTION_GROUPS.items() for verb in verbs
}
_ZH_VERB_RE = re.compile("|".join(sorted(_ZH_VERB_TO_GROUP, key=len, reverse=True)))
_ZH_NEG_BEFORE_VERB = re.compile(r"(?<![\u4e00-\u9fff])不(?=" + _ZH_VERB_RE.pattern + r")")
_ZH_CLAUSE_BOUNDARY = re.compile(
    r"[,、]\s*(?:(?:然后|并且|而且|但是?)\s*)?"
    r"(?=(?:" + _ZH_NEGATION + r"|勿|别|不?(?:" + _ZH_VERB_RE.pattern + r")))"
)
_ZH_INTERNAL_SPACE = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])")
_ZH_MODIFIER_NOUN = re.compile(r"^(?:文件|日志|数据|记录|快照|目录|路径|空间|策略|规则|引擎)")
_ZH_MODIFIER_VERBS = frozenset({"归档", "存储", "存档"})

_EN_MID_VERB_PRECEDERS = frozenset(
    {
        "are",
        "is",
        "be",
        "being",
        "been",
        "will",
        "shall",
        "should",
        "must",
        "may",
        "might",
        "can",
        "could",
        "would",
        "to",
        "only",
        "always",
        "also",
        "still",
        "automatically",
        "immediately",
        "periodically",
        "regularly",
    }
)
_NON_VERB_STARTERS = _QUERY_STOPWORDS | {
    "all",
    "any",
    "both",
    "each",
    "either",
    "every",
    "few",
    "here",
    "less",
    "many",
    "more",
    "most",
    "much",
    "neither",
    "new",
    "no",
    "none",
    "old",
    "only",
    "other",
    "same",
    "several",
    "some",
    "such",
    "than",
    "then",
    "there",
    "very",
    "after",
    "before",
    "during",
    "until",
    "without",
    "within",
    "into",
    "onto",
    "over",
    "under",
    "between",
    "through",
    "about",
    "against",
    "per",
    "via",
    "also",
    "still",
    "just",
    "even",
    "now",
    "yet",
    "soon",
    "always",
    "sometimes",
    "often",
    "rarely",
    "usually",
}
_EN_WORD_RE = re.compile(r"^[a-z][a-z-]*$")
_CJK_ONLY_RE = re.compile(r"^[\u4e00-\u9fff]+$")
_ZH_NON_VERB_PREFIX = frozenset(
    {
        "所有",
        "全部",
        "每个",
        "任何",
        "其他",
        "本地",
        "线上",
        "生产",
        "测试",
        "默认",
        "当前",
        "历史",
        "外部",
        "内部",
        "临时",
        "原始",
        "最新",
        "不同",
    }
)
_NEG_OBJ_PREFIX = "\x00neg:"
_DURATION_OBJECT_PREFIX = "\x00duration:"
_EN_BEFORE_DURATION = re.compile(r"\s+(?:for|after|before|within|over|every)$")
_ZH_AFTER_DURATION = re.compile(r"^(?:之?前|之?后)(?:的)?")
_OBJECT_LABEL = re.compile(r"[a-z][a-z -]*|[\u4e00-\u9fff]+")
_POSITIVE_GROUPS = frozenset({"enable", "retain", "emit"})


def _same_unknown_verb(first, second):
    if first == second:
        return True
    if not (_EN_WORD_RE.fullmatch(first) and _EN_WORD_RE.fullmatch(second)):
        return False
    return second in _verb_forms(first) or first in _verb_forms(second)


def _extract_action(text):
    """Return (clause_key, action_tag, bare_object) for a normalized clause."""
    if not text:
        return text, None, None
    zh_hits = [
        m
        for m in _ZH_VERB_RE.finditer(text)
        if not (
            m.start() > 0
            and m.group(0) in _ZH_MODIFIER_VERBS
            and _ZH_MODIFIER_NOUN.match(text[m.end() :])
        )
    ]
    if len(zh_hits) == 1:
        match = zh_hits[0]
        group = _ZH_VERB_TO_GROUP[match.group(0)]
        key = " ".join((text[: match.start()] + "<act>" + text[match.end() :]).split())
        if key != "<act>":
            bare = text[match.end() :].strip() if match.start() == 0 else None
            return key, ("known", group), bare
    parts = text.split(None, 1)
    if len(parts) == 2 and _EN_WORD_RE.fullmatch(parts[0]):
        lead, rest = parts[0], _ARTICLES.sub("", parts[1]).strip()
        if rest:
            if lead in _EN_VERB_TO_GROUP:
                return f"<act> {rest}", ("known", _EN_VERB_TO_GROUP[lead]), rest
            words = text.split()
            mid_hits = [
                idx
                for idx in range(1, len(words))
                if words[idx] in _EN_VERB_TO_GROUP
                and words[idx - 1] in _EN_MID_VERB_PRECEDERS
            ]
            if len(mid_hits) == 1:
                idx = mid_hits[0]
                group = _EN_VERB_TO_GROUP[words[idx]]
                rebuilt = " ".join(
                    "<act>" if i == idx else word for i, word in enumerate(words)
                )
                return _ARTICLES.sub("", rebuilt).strip(), ("known", group), None
            if lead not in _NON_VERB_STARTERS and len(lead) >= 2:
                return f"<act> {rest}", ("unknown", lead), rest
    if (
        len(text) >= 4
        and _CJK_ONLY_RE.fullmatch(text[:2])
        and text[:2] not in _ZH_NON_VERB_PREFIX
    ):
        prefix, rest = text[:2], text[2:].strip()
        if rest and not rest[0].isascii():
            return f"<act>{rest}", ("unknown", prefix), rest
    return _ARTICLES.sub("", text).strip(), None, None


def _duration_object(clause, action):
    """Recognize a single timed action or a duration written against an object label."""
    matches = list(_DURATION.finditer(clause))
    if len(matches) != 1:
        return None
    duration = matches[0]
    left, right = clause[: duration.start()].strip(), clause[duration.end() :].strip()
    explicit_label = left.endswith((":", "="))
    left = left.rstrip(":= ").strip()
    before = _EN_BEFORE_DURATION.search(left)
    if before:
        left = left[: before.start()]
    right = _ZH_AFTER_DURATION.sub("", right).strip()
    if right and left and not _CJK_ONLY_RE.fullmatch(left + right):
        return None
    text = left + right
    if action and action[0] == "known":
        key, reduced_action, _ = _extract_action(text)
        if reduced_action == action:
            text = re.sub(r"\s+(?:are|is|be)\s+<act>$", "", key)
            text = text.replace("<act>", "").strip()
        else:
            return None
    elif not (explicit_label or _CJK_ONLY_RE.fullmatch(text) or (before and " " not in text)):
        return None
    text = _ARTICLES.sub("", text).strip()
    if not _OBJECT_LABEL.fullmatch(text):
        return None
    number, unit = duration.groups()
    return _DURATION_OBJECT_PREFIX + "\x00".join(
        (number, unit.strip(" -").removesuffix("s"), text)
    )


def _signature(clause):
    cues = {}
    clause = _BULLET.sub("", clause).strip()
    if not clause:
        return None, {}, None
    exception = _EXCEPTION.search(clause)
    if exception:
        cues["exception"] = clause[exception.start() :].strip()
        clause = clause[: exception.start()].strip()

    count = 0
    clause, lead_neg = _LEAD_NEG_MODAL.subn(" ", clause)
    count += lead_neg
    clause = clause.strip()
    if not lead_neg:
        clause, mid_neg = _MID_CANNOT.subn(" can ", clause)
        count += mid_neg
    clause, gen_neg = _NEGATION.subn(" ", clause)
    count += gen_neg
    clause, zh_neg = _ZH_NEG_BEFORE_VERB.subn("", clause)
    count += zh_neg
    clause = _ZH_INTERNAL_SPACE.sub("", " ".join(clause.strip(" ,").split()))
    clause, imp_neg = _IMPLICIT_NEG_EN.subn("", clause)
    count += imp_neg

    if count > 1:
        return None, {}, None  # No attempt to interpret double negation.
    if count:
        cues["negation"] = True
    else:
        clause = _LEADING_FILLER.sub("", clause).strip()

    timed_clause = clause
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

    cleaned = " ".join(clause.strip(" ,").split())
    key, action, bare = _extract_action(cleaned)
    if action is not None:
        cues["action"] = action
    raw_neg_obj = (
        cleaned
        if (cues.get("negation") and (action is None or action[0] == "unknown"))
        else None
    )
    duration_obj = _duration_object(timed_clause, action) if "unit" in cues else None
    return key, cues, (bare, raw_neg_obj, duration_obj)


def _clauses(text):
    for part in _BOUNDARY.split(text):
        exception = _EXCEPTION.search(part)
        main = part[: exception.start()] if exception else part
        clauses = _ZH_CLAUSE_BOUNDARY.split(main)
        if exception:
            clauses[-1] += part[exception.start() :]
        yield from clauses


def clause_index(text):
    """Index only local wording. Do not store the summary or return it in diagnostics."""
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    text = re.sub(r"[^\S\n]+", " ", text)
    text = text.replace("**", "").replace("`", "")
    index, durations = {}, {}
    for clause in _clauses(text):
        key, cues, obj_info = _signature(clause.strip())
        if key:
            entry = dict(cues)
            if obj_info and obj_info[0]:
                entry["_bare"] = obj_info[0]
            index.setdefault(key, []).append(entry)
        if obj_info and obj_info[1]:
            index.setdefault(_NEG_OBJ_PREFIX + obj_info[1], []).append(cues)
        if obj_info and obj_info[2]:
            action = cues.get("action")
            index.setdefault(obj_info[2], []).append(
                (action if action and action[0] == "known" else None, bool(cues.get("negation")))
            )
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


def _actions_match(first, second):
    if first == second:
        return True
    if first is None or second is None:
        return False
    if first[0] == "unknown" and second[0] == "unknown":
        return _same_unknown_verb(first[1], second[1])
    return False


def _cue_diffs(original, current):
    diffs = set()
    for cue in (original.keys() | current.keys()) - {"_bare"}:
        if cue == "action":
            if not _actions_match(original.get("action"), current.get("action")):
                diffs.add("action")
        elif original.get(cue) != current.get(cue):
            diffs.add(cue)
    return diffs


def _is_unknown_only_action_diff(original, current, diffs):
    if diffs != {"action"}:
        return False
    orig_action, cur_action = original.get("action"), current.get("action")
    return (orig_action is not None and orig_action[0] == "unknown") or (
        cur_action is not None and cur_action[0] == "unknown"
    )


def analyze_qualifiers(quote, summary_index):
    """Return (changed_cues, all_clauses_preserved) as review hints, never auto-edits."""
    findings = set()
    clauses, durations = clause_index(quote)
    summary_clauses, summary_durations = summary_index
    for pair, units in durations.items():
        candidates = summary_durations.get(pair)
        if candidates and units.isdisjoint(candidates):
            findings.add("unit")
    for key, actions in clauses.items():
        if not key.startswith(_DURATION_OBJECT_PREFIX):
            continue
        candidates = summary_clauses.get(key, ())
        required_actions = {pair for pair in actions if pair[0] is not None}
        if (None, False) in candidates and required_actions.difference(candidates):
            findings.add("action_missing")
    rule_keys = [
        k for k in clauses if not k.startswith((_NEG_OBJ_PREFIX, _DURATION_OBJECT_PREFIX))
    ]
    matched_keys = 0
    for key in rule_keys:
        originals = clauses[key]
        if len(originals) != 1:
            continue
        original = originals[0]
        candidates = summary_clauses.get(key, ())
        has_exact_match = any(not _cue_diffs(original, cur) for cur in candidates)
        if has_exact_match:
            matched_keys += 1
        for current in candidates:
            diffs = _cue_diffs(original, current)
            if not diffs:
                continue
            # When another clause already preserves this rule cleanly, do not alarm on an
            # extra unknown-verb action on the same object (e.g. "Archive logs. Inspect logs.").
            if has_exact_match and _is_unknown_only_action_diff(original, current, diffs):
                continue
            findings.update(diffs)
        bare_obj = original.get("_bare")
        orig_action = original.get("action")
        if (
            bare_obj
            and not original.get("negation")
            and orig_action
            and orig_action[0] == "known"
            and orig_action[1] in _POSITIVE_GROUPS
            and (_NEG_OBJ_PREFIX + bare_obj) in summary_clauses
        ):
            findings.add("negation")
    preserved_all = bool(rule_keys) and matched_keys == len(rule_keys) and not findings
    return sorted(findings), preserved_all


def changed_qualifiers(quote, summary_index):
    """Return hints for human review, never a replacement decision."""
    findings, _ = analyze_qualifiers(quote, summary_index)
    return findings


_REQUIREMENT = re.compile(
    r"不需要|不必|无需|无须|必须|需要|务必|"
    r"\b(?:does not need|do not need|no longer requires?|requires?|needs?)\b", re.I
)
_OPPOSITES = {frozenset(pair) for pair in (("enable", "disable"), ("retain", "delete"), ("emit", "omit"))}


def _requirements(text):
    result = {}
    for clause in _clauses(unicodedata.normalize("NFKC", text).casefold()):
        parts = list(_REQUIREMENT.finditer(clause))
        if len(parts) != 1:
            continue
        marker = parts[0]
        key = (clause[:marker.start()].strip(), clause[marker.end():].strip())
        if any(key):
            required = not marker.group().startswith(("不", "无", "do ", "does ", "no "))
            result.setdefault(key, set()).add(required)
    return result


def opposing_clauses(first, second):
    """Require the same clause scope. Never treat unrelated negative words as a flip."""
    a, b = _requirements(first), _requirements(second)
    if any(a[key].isdisjoint(b[key]) for key in a.keys() & b.keys()):
        return True
    left, right = clause_index(first)[0], clause_index(second)[0]
    for key in left.keys() & right.keys():
        if key.startswith((_NEG_OBJ_PREFIX, _DURATION_OBJECT_PREFIX)):
            continue
        if len(left[key]) != 1 or len(right[key]) != 1:
            continue
        old, new = left[key][0], right[key][0]
        diffs = _cue_diffs(old, new)
        if diffs == {"negation"}:
            return True
        if diffs == {"action"}:
            actions = (old.get("action"), new.get("action"))
            if all(a and a[0] == "known" for a in actions) and frozenset(a[1] for a in actions) in _OPPOSITES:
                return True
    return False
