"""Review explicit changes to the scope or prerequisite of a matching instruction."""

import re
import unicodedata
from dataclasses import dataclass

# Only named environments, common scope quantifiers and the workstation/Spark distinction
# are recognized here. The remaining words must still identify the same command and object.
_SCOPE_NAMES = {
    "all environments": r"all\s+environments?|every\s+environment|(?:所有|全部|各个|任意)环境|全环境",
    "production": r"production(?:\s+environment)?|prod(?:\s+environment)?|(?:生产|正式|线上)环境|生产服",
    "staging": r"staging(?:\s+environment)?|预发布环境",
    "test": r"test\s+environment|(?:测试|试验)环境|测试服",
    "development": r"(?:dev|development)\s+environment|开发环境",
    "workstation": r"(?:the\s+)?workstation|(?:本地)?工作站",
    "spark": r"(?:dgx\s+)?spark",
}
_SCOPE = re.compile(
    r"(?:(?<![a-z0-9_-])(?:(?:only|exclusively|solely)\s+)?"
    r"(?P<en_direction>from|in|on|at|to|into)\s+(?:the\s+)?|"
    r"(?P<zh_direction>从|在|于|到|往)\s*)?"
    r"(?<![a-z0-9_-])(?P<label>"
    + "|".join(
        f"(?P<scope_{i}>{pattern})" for i, pattern in enumerate(_SCOPE_NAMES.values())
    )
    + r")(?![a-z0-9_-])(?:\s*(?P<zh_postposition>上的|中的|里的|上|中|里|的))?"
)
_SCOPE_GROUPS = tuple(_SCOPE_NAMES)
_DESTINATIONS = {"to", "into", "到", "往"}
_DEVICE_SCOPES = {"workstation", "spark"}
_BOUNDARY = re.compile(r"[;!?。\n]+|\.(?!\d)")
_LIST_PREFIX = re.compile(r"^(?:[-*•]+|\d+[.)])\s+")
_ZH_PREFIX_CONDITION = re.compile(
    r"^(?:"
    r"(?:只有|只在|仅在|在)(?P<required>.+?)\s*,?\s*(?:才可以|才能|才|方可)"
    r"|(?:如果|若|当)(?P<if_clause>.+?)(?:\s*,\s*(?:就|则)?|就|则)"
    r"|除非(?P<unless_clause>.+?)\s*,?\s*否则"
    r")\s*(?P<command>.+)$"
)
_ZH_TIME_CONDITION = re.compile(
    r"^(?:只有|只在|仅在|在)(.+?)(?:之后|以后|后)\s*,?\s*(.+)$"
)
_ZH_SUFFIX_CONDITION = re.compile(r"^(.+?)[, ]*(?:前提是|仅当|条件是)(.+)$")
_EN_CONDITION = (
    r"(?:only\s+(?:if|when|after)|provided(?:\s+that)?|as\s+long\s+as|if|when|after)"
)
_EN_PREFIX_CONDITION = re.compile(rf"^{_EN_CONDITION}\s+([^,]+),\s*(.+)$")
_EN_SUFFIX_CONDITION = re.compile(rf"^(.+?)[, ]+{_EN_CONDITION}\s+(.+)$")
_EN_PREFIX_UNLESS = re.compile(r"^unless\s+([^,]+),\s*(.+)$")
_EN_SUFFIX_UNLESS = re.compile(r"^(.+?)[, ]+unless\s+(.+)$")
_EN_LEADING_WORDS = re.compile(r"^(?:(?:please|always|only|must|should|just|then)\s+)+")
_ZH_LEADING_WORDS = re.compile(r"^(?:然后|再|并且|并|请(?!勿)|仅|只能|只需|只|务必)+")
_NEGATION = re.compile(
    r"^(?:(?:do\s+not|don't|never|not|cannot|can't)\s+|不要|不得|请勿|不能|严禁|禁止|勿|别|不)"
)
_EN_ARTICLES = re.compile(r"\b(?:the|a|an)\s+")
_HAS_CJK = re.compile(r"[\u3400-\u9fff]")
_SIMPLE_TIME = re.compile(
    r"(?:\d+(?:\.\d+)?\s*[- ]?(?:"
    r"seconds?|minutes?|hours?|days?|weeks?|months?|years?|秒|分钟|小时|天|周|个月|年)"
    r"|[a-z]+day|midnight|noon|\d{1,2}:\d{2}(?:\s+utc)?)$"
)
_CONDITION_ALIASES = (
    (re.compile(r"\b(?:succeeded|succeeds|successful|passes|passed)\b"), "success"),
    (re.compile(r"\b(?:failed|fails|unsuccessful)\b"), "failure"),
    (re.compile(r"验证(?:成功|合格|通过)"), "验证通过"),
    (re.compile(r"验证(?:未通过|未成功|不合格|失败)"), "验证失败"),
)
_ACTIONS = {
    "archive": (r"archiv(?:e|es|ed|ing)", r"归档|存档"),
    "retain": (r"retain(?:s|ed|ing)?|keep(?:s|ing)?", r"保留|留存"),
    "delete": (
        r"delete(?:s|d)?|deleting|remove(?:s|d)?|removing|purge(?:s|d)?|purging",
        r"删除|移除|删掉|清除",
    ),
    "restart": (r"restart(?:s|ed|ing)?|reboot(?:s|ed|ing)?", r"重启|重新启动"),
    "start": (r"start(?:s|ed|ing)?|launch(?:es|ed|ing)?", r"启动|开启"),
    "stop": (r"stop(?:s|ped|ping)?|shut\s+down", r"停止|停用|关闭"),
    "enable": (r"enable(?:s|d)?|enabling", r"启用"),
    "disable": (r"disable(?:s|d)?|disabling", r"禁用"),
    "deploy": (r"deploy(?:s|ed|ing)?", r"部署"),
    "upload": (r"upload(?:s|ed|ing)?", r"上传"),
    "publish": (r"publish(?:es|ed|ing)?", r"发布"),
    "send": (r"send(?:s|ing)?", r"发送"),
    "write": (r"write(?:s)?|writing|wrote", r"写入"),
    "read": (r"read(?:s|ing)?", r"读取"),
    "run": (r"run(?:s|ning)?|execute(?:s|d)?|executing", r"运行|执行"),
    "copy": (r"cop(?:y|ies|ied|ying)", r"复制"),
    "move": (r"move(?:s|d)?|moving", r"移动|迁移"),
}
_ACTION_NAMES = tuple(_ACTIONS)
_OPPOSING_ACTIONS = {
    frozenset({"archive", "delete"}),
    frozenset({"retain", "delete"}),
    frozenset({"enable", "disable"}),
    frozenset({"start", "stop"}),
}
_EN_ACTION = re.compile(
    r"^(?:"
    + "|".join(
        f"(?P<action_{i}>{forms[0]})" for i, forms in enumerate(_ACTIONS.values())
    )
    + r")\s+"
)
_ZH_ACTION = re.compile(
    r"^(?:"
    + "|".join(
        f"(?P<action_{i}>{forms[1]})" for i, forms in enumerate(_ACTIONS.values())
    )
    + r")"
)

_COMMAND_SEPARATOR = re.compile(
    r"\s+(?:and|but)\s+(?=(?:"
    + "|".join(forms[0] for forms in _ACTIONS.values())
    + r")\s)|"
    r",\s*(?=(?:然后|再|并且|并|仅|只|请|不要)*(?:"
    + "|".join(forms[1] for forms in _ACTIONS.values())
    + r"))"
)
_CONDITION_SEPARATOR = re.compile(r",\s*(?=只有|除非|只在|仅在|如果|若)")
_SCOPE_MARKER = "\x00"
_SCOPE_JOIN = re.compile(r"\x00(?:\s*(?:,|and|or|和|与|及|、)\s*\x00)+")


@dataclass(frozen=True)
class _Instruction:
    action: str
    target: str
    negated: bool
    scope: frozenset[tuple[str, str]]
    condition: str


def _normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return text.replace("**", "").replace("`", "").replace("，", ",")


def _condition(text):
    text = _EN_ARTICLES.sub("", text).strip(" ,")
    text = re.sub(r"(?:之后|以后|后)$", "", text)
    for pattern, replacement in _CONDITION_ALIASES:
        text = pattern.sub(replacement, text)
    # Ignore an optional auxiliary when the surrounding prerequisite is otherwise matched.
    text = re.sub(r"\b(?:has|have|had)\s+(?=(?:success|failure)\b)", "", text)
    return " ".join(text.split())


def _split_condition(clause):
    match = _ZH_PREFIX_CONDITION.match(clause)
    if match:
        if match["unless_clause"]:
            return match["command"], "unless " + _condition(match["unless_clause"])
        return match["command"], _condition(match["required"] or match["if_clause"])
    match = _EN_PREFIX_UNLESS.match(clause)
    if match:
        return match[2], "unless " + _condition(match[1])
    match = _EN_SUFFIX_UNLESS.match(clause)
    if match:
        return match[1], "unless " + _condition(match[2])
    for pattern in (_ZH_TIME_CONDITION, _EN_PREFIX_CONDITION):
        match = pattern.match(clause)
        if match and not _SIMPLE_TIME.fullmatch(match[1].strip()):
            return match[2], _condition(match[1])
    for pattern in (_ZH_SUFFIX_CONDITION, _EN_SUFFIX_CONDITION):
        match = pattern.match(clause)
        if match and not _SIMPLE_TIME.fullmatch(match[2].strip()):
            return match[1], _condition(match[2])
    return clause, ""


def _parse_instruction(command, condition):
    scopes = set()

    def extract_scope(match):
        label = next(
            _SCOPE_GROUPS[i] for i in range(len(_SCOPE_GROUPS)) if match[f"scope_{i}"]
        )
        direction = match["en_direction"] or match["zh_direction"]
        if label in _DEVICE_SCOPES and not (direction or match["zh_postposition"]):
            # A bare product name can be part of the object (for example, a Spark job).
            return match[0]
        scopes.add(("destination" if direction in _DESTINATIONS else "location", label))
        return _SCOPE_MARKER

    command = _SCOPE_JOIN.sub(" ", _SCOPE.sub(extract_scope, command))
    command = command.replace(_SCOPE_MARKER, " ").strip(" ,")
    command = _EN_ARTICLES.sub("", command)
    command = _ZH_LEADING_WORDS.sub("", _EN_LEADING_WORDS.sub("", command)).strip()
    command, negated = _NEGATION.subn("", command)
    command = command.lstrip()
    match = _EN_ACTION.match(command) or _ZH_ACTION.match(command)
    if match is None:
        return None
    target = command[match.end() :].strip(" ,")
    target = re.sub(r"^only\s+|^(?:仅|只)\s*", "", target)
    if _HAS_CJK.search(target):
        target = re.sub(r"\s+", "", target)
    else:
        target = " ".join(target.split())
    if not target:
        return None
    return _Instruction(
        _ACTION_NAMES[int(match.lastgroup.removeprefix("action_"))],
        target,
        bool(negated),
        frozenset(scopes),
        condition,
    )


def _instructions(text):
    for sentence in _BOUNDARY.split(_normalize(text)):
        sentence = _LIST_PREFIX.sub("", sentence.strip())
        for clause in _CONDITION_SEPARATOR.split(sentence):
            command, condition = _split_condition(clause)
            # Keep conjunctions in noun lists. Split only before another known action.
            start = 0
            for separator in _COMMAND_SEPARATOR.finditer(command):
                instruction = _parse_instruction(
                    command[start : separator.start()], condition
                )
                if instruction:
                    yield instruction
                start = separator.end()
            instruction = _parse_instruction(command[start:], condition)
            if instruction:
                yield instruction


def changed_scope(quote: str, summary: str) -> list[str]:
    """Return explicit scope or condition changes on a matched action and object."""
    by_target = {}
    originals = set(_instructions(quote))
    current_rules = set(_instructions(summary))
    for rule in originals:
        by_target.setdefault((rule.action, rule.target, rule.negated), set()).add(rule)
    changes = set()
    for current in current_rules:
        expected = by_target.get((current.action, current.target, current.negated), ())
        if not expected or current in expected:
            continue
        scope_rules = [
            rule for rule in expected if rule.condition == current.condition
        ] or expected
        conditional_rules = [
            rule for rule in expected if rule.scope == current.scope
        ] or expected
        if any(rule.scope for rule in scope_rules) and all(
            current.scope != rule.scope for rule in scope_rules
        ):
            changes.add("scope")
        if any(rule.condition for rule in conditional_rules) and all(
            current.condition != rule.condition for rule in conditional_rules
        ):
            changes.add("condition")
    # A matching object can change both action and scope. Only compare opposing actions
    # when the original instruction is absent, so a separate operation can coexist.
    for rule in originals - current_rules:
        if rule.scope and any(
            current.scope
            and current.scope != rule.scope
            and current.target == rule.target
            and current.negated == rule.negated
            and frozenset({current.action, rule.action}) in _OPPOSING_ACTIONS
            for current in current_rules
        ):
            changes.add("scope")
    return sorted(changes)
