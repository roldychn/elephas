"""English and Chinese conversation non-retention cues used by the selected-turn importer."""

import re
import unicodedata

FLAGS = re.I


def rx(pattern):
    return re.compile(pattern, FLAGS)


PRIVATE = rx(
    r"(?:别|不用|不要|不必|不准|无需|禁止|不想|不需要|先不|不许)(?:再|把|将|给|帮我|自动|长期|永久|向|往|到|传|写|录|放|进|入|任何|这[^，。！？;；\n]{0,24}|上[^，。！？;；\n]{0,18}){0,8}(?:记[住录忆]|记下|存(?:入|进|档|储|到|下来|下|图|图片|这张|库)?|入库|归档|留档|留痕|写入(?:记忆|RAG)|同步到\s*RAG)|(?:别记|不记了|不入库|不留痕|不要记)(?:[这它我，。！\s]|$)|(?:只|仅)(?:看|读)(?:一下)?(?:就好|就行)|阅后即焚|off[ -]the[ -]record|(?:do not|don't|don’t|never|no need to|shouldn't)\s+(?:ever\s+|automatically\s+)?(?:save|store|remember|record|retain|log|archive|memorize|persist|index)\b|(?:keep|leave)\s+(?:this|it|that).{0,22}(?:out of|off)\s+(?:memory|rag|the record)|\bno (?:memory|logging|archiving)\b"
)

NON_RETENTION = rx(
    r"(?:不(?:用|必|要|许|需要|必再)?|别(?:再)?|莫|免|甭|禁止|没有必要|无需|无须)(?!忘|担心|介意|妨)[^，。！？;；\n]{0,32}?(?:记(?:到|进|下来|下|着|住|入|在|录|忆库|[了啊吧哈哦嘛。,，;；\s]|$)|保存|留存|存(?:档|下来|进|入|到|[了啊吧哈哦嘛。,，;；\s]|$)|进(?:\s*rag|[记忆向量知識识图图库])|归档|入库|留[底档痕]|落盘|长期保留|写[入进](?:\s*RAG|[库记備备])|(?:传|发|同步)(?:上去|到|进).{0,12}(?:RAG|知识库|记忆库))|(?:只给你看|看过就好|看完就忘|不留(?:下)?(?:任何)?(?:记录|痕迹))|(?:don.t|do not|never)\s+(?:put|add|send|sync|write|upload|keep)\b.{0,55}\b(?:rag|index|memory|database|archive|store|record)\b|(?:not|shouldn.t)\s+(?:be )?(?:saved|stored|remembered|archived|indexed)\b"
)

FOLLOW = rx(
    r"^(?:继续|嗯|对|好(?:的)?|是的|然后呢|这(?:个|张|段)|那(?:个|张|段)|关于(?:刚才|这张)|再(?:看|说)|接着|(?:yes|ok|continue|and then|what about (?:it|that)))"
)

SESSION = rx(
    r"整(?:段|个|场)|整个会话|本次会话|本轮对话|这(?:个|段|次)(?:聊天|会话|对话)|this (?:whole |entire )?(?:chat|session|conversation)"
)

PREVIOUS = rx(
    r"上一(?:条|句|段|张)|前一(?:条|句|张)|刚才(?:那|的)|前面那|previous (?:message|turn|image)|last (?:message|turn|photo)|what I just"
)

RESUME = rx(
    r"(?:恢复|重新开启|可以继续)(?:自动)?(?:记忆|记录|保存)|(?:resume|re-enable) (?:saving|memory)"
)


def is_private(text):
    # A question about the feature does not authorize storing the surrounding message.
    normalized = unicodedata.normalize("NFKC", text)
    return bool(
        PRIVATE.search(normalized)
        or NON_RETENTION.search(normalized)
        or re.search(r"(?:只|仅)(?:看|读)(?:一下)?[，,、\s]*(?:不|勿)(?:存|记|留)", normalized)
    )


INJECTED_PROMPT = rx(
    r"^\s*(?:<environment_context>|#\s*AGENTS\.md\s+instructions|<instructions>|<heartbeat>|<automation\b|<app-context\b|<system-reminder>|<multi_agent_\w+>|you are running as a scheduled heartbeat\b)"
)


def is_injected_prompt(text):
    normalized = unicodedata.normalize("NFKC", text)
    return bool(INJECTED_PROMPT.search(normalized))
