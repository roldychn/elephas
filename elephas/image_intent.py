"""Interpret the user's own attachment-retention instructions in the current message."""

import re
import unicodedata

# Quoted material, code, and Markdown block quotes are examples or content to inspect.
QUOTED = re.compile(
    r'\x60\x60\x60[\s\S]*?(?:\x60\x60\x60|$)|\x60[^\x60\n]*\x60|“[^”\n]*”|「[^」\n]*」|『[^』\n]*』|‘[^’\n]*’|"[^"\n]*"|(?<!\w)\x27[^\x27\n]*\x27(?!\w)|^\s*>[^\n]*',
    re.M,
)
SPLIT = re.compile(r"[。！？!?；;，,\n]|(?:但是|不过|改成|\bbut\b|\binstead\b)", re.I)
META = re.compile(
    r"(?:图(?:片|像)?(?:上|中|里)|截图(?:上|中|里)|按钮|原文|文案|标语|提示词).{0,8}(?:写着|显示|印着|意思|写的是|叫做|提到|翻译)|(?:有人|别人|他说|她说|举例|假设).{0,8}(?:说|写|问)|^(?:如果|假如|例如|翻译|解释|为什么|为啥|怎么会|是不是)|(?:原来|之前|上次).{0,6}(?:说过|写过)|\b(?:says?|reads?|means?|translate|captioned|hypothetical|if (?:i|someone) (?:say|said)|why (?:do|was|is|would))\b",
    re.I,
)
NEG = (
    r"(?:先别|暂别|不要|不用|不必|无需|勿|别|甭|不想|不需要|不允许|不让|不希望|禁止|不)"
)
ACT = r"(?:保存|存储|存档|存入|存进|存到|存下|留存|保留|收录|归档|收藏|记录|记住|记下|写进|写入|放进|放入|收进|收入(?:记忆|知识库)|留在(?:记忆|知识库|rag)|当成(?:长期)?记忆|作为(?:长期)?记忆|留(?:下来|作记录)|留(?=[这那第图照]|$)|上传|传到(?:rag|知识库)|进(?:入)?(?:\s*rag|知识库|记忆库)|入库|(?<!内)存(?!在|疑|款|量|活|取)|记(?!得|号|者|录片|错|反|混|岔)|留底|留档)"
EN_ACT = r"(?:save|store|archive|index|remember|retain|keep|log|memorize|record)"
TARGET = r"(?:\s|再|也|都|给我|帮我|替我|给它|把|将|把它|进|让|你|系统|被|被你|往|在|到|这[个张份些组]|本[张次]|图[片像]?|照片|截图|相片|附件|它们?|[一二两三四五六七八九十\d]+张|第|自动|永久|长期|直接|任何形式|rag|知识库|记忆库|里){0,15}"
EXCLUDE = re.compile(
    NEG
    + TARGET
    + ACT
    + r"|(?:请)?(?:阅后即焚|看完(?:就)?删|仅供本次(?:查看|对话|参考)|只(?:能|供)?(?:临时)?看(?:一[下眼]|看)?(?:就好|就行|即可|就够了)|仅供(?:查看|阅览)|仅限本次(?:查看|对话)|别留下记录|仅在(?:这次|本次)对话里(?:看|用))|\b(?:do not|don[’']t|never|no need to|please skip|avoid)\s+(?:(?:automatically|ever|also)\s+)?"
    + EN_ACT
    + r"\b|\b(?:don[’']t|do not|never)\s+(?:add|put|send|write|upload)\b.{0,50}\b(?:rag|memory|archive|knowledge base)\b|\b(?:off the record|for this (?:chat|conversation) only|just for this (?:chat|conversation)|view[ -]only)\b",
    re.I,
)
INCLUDE = re.compile(
    r"(?:不要|别)忘(?:了|记)?(?:帮我)?"
    + ACT
    + r"|(?:别|不要|不是(?:让你|说)?|并非(?:让你)?|没说|没有说)(?:不|别|不要|不让|不用)"
    + TARGET
    + ACT
    + r"|(?:请|务必|记得|需要|还是|可以|要|帮我|麻烦|只|仅|就)"
    + TARGET
    + ACT
    + r"|(?:存进|加入|放进|记到|写入|存到)\s*(?:rag|知识库|记忆库)|\b(?:please |do |must |only )"
    + EN_ACT
    + r"\b|\bdon[’']t forget to "
    + EN_ACT
    + r"\b",
    re.I,
)
OTHER_TARGET = re.compile(
    r"(?:存|保留|记录|记|save|store|keep).{0,12}(?:桌面|相册|手机里|下载目录|磁盘|本地文件|desktop|camera roll|downloads? folder)",
    re.I,
)
THIS = re.compile(
    r"这(?:一)?张|本张|这张照片|\bthis (?:one|image|photo|file|picture)\b", re.I
)
ONLY = re.compile(
    r"只(?:要|需要|允许|用)?(?:帮我)?(?:存|保留|记|收录|留)|仅(?:存|保留|记|收录|留)|\bonly\s+(?:save|keep|archive|store)\b",
    re.I,
)
ORDINAL = re.compile(
    r"第\s*([一二两三四五六七八九十\d]+)\s*(?:张|幅|个|份)?|(?:图片?|照片|image|photo|picture|file)\s*[#＃]?\s*(\d+)\b|\b(first|second|third|fourth|fifth|last)\s*(?:one|image|photo|picture|file)?\b|(最后)(?:一)?张",
    re.I,
)
NAMES = ["一", "二", "三", "四", "五", "六", "七", "八", "九", "十"]
EN_NUM = ["first", "second", "third", "fourth", "fifth"]


def positions(clause, count):
    result = []
    for hit in ORDINAL.finditer(clause):
        value = next(x for x in hit.groups() if x)
        if value.isdigit():
            n = int(value)
        elif value in ("last", "最后"):
            n = count
        elif value == "两":
            n = 2
        elif value in NAMES:
            n = NAMES.index(value) + 1
        elif value in EN_NUM:
            n = EN_NUM.index(value) + 1
        else:
            continue
        if 1 <= n <= count:
            result.append(n - 1)
    return result


def apply_caption(mask, text, current=None, album=False):
    """Apply one user's instruction; Telegram singles own their captions and albums share theirs."""
    message = QUOTED.sub(" ", unicodedata.normalize("NFKC", text or "")).casefold()
    # Two Chinese ordinal directives can be placed together without punctuation.
    message = re.sub(
        r"(第[一二两三四五六七八九十0-9]+张[^第，。；,;\n]*(?:别存|不存|要存|保存))(?=第)",
        r"\1，",
        message,
    )
    for clause in SPLIT.split(message):
        clause = clause.strip()
        if not clause or META.search(clause):
            continue
        if OTHER_TARGET.search(clause) and "rag" not in clause:
            continue
        if re.search(r"(?:不要|不用)保存(?:了)?吗$", clause) and not re.search(
            r"能|可以|麻烦", clause
        ):
            continue
        negative = EXCLUDE.search(clause)
        positive = INCLUDE.search(clause)
        if not negative and not positive:
            continue
        # A double negative and "don't forget to save" request retention.
        retain = bool(
            positive
            and (
                not negative
                or positive.start() <= negative.start()
                and positive.end() >= negative.end()
            )
        )
        indices = positions(clause, len(mask))
        if indices and retain and ONLY.search(clause):
            mask[:] = [False] * len(mask)
        if not indices:
            indices = (
                [current]
                if current is not None and (not album or THIS.search(clause))
                else range(len(mask))
            )
        for index in indices:
            mask[index] = retain


def capture_mask(text, count):
    mask = [True] * count
    apply_caption(mask, text)
    return mask
