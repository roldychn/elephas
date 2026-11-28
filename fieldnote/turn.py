"""Import a selected verbatim user turn from a caller-supplied Codex rollout."""

import json
from pathlib import Path

from .image_intent import capture_mask
from .retention import FOLLOW, PREVIOUS, RESUME, SESSION, is_private
from .server import decode_image

REPLY = "<send_user_message_question_reply>"


def from_turn(book, path, *, title, quote, source=None, attachment=None, replaces=None):
    if not isinstance(quote, str) or not quote.strip():
        raise ValueError("Select a nonempty, exact quote")
    calls = {}
    matches = []
    withheld = set()
    session_off = False
    prior = None
    previous_off = False
    with Path(path).open(encoding="utf-8") as stream:
        for lineno, line in enumerate(stream, 1):
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("type") == "session_meta":
                meta = event.get("payload", {})
                origin = meta.get("source")
                if (
                    isinstance(origin, dict)
                    or origin in {"exec", "mcp", "cron", "automation"}
                    or meta.get("agent_path") not in {None, "/root"}
                    or meta.get("thread_source") in {"automation", "heartbeat"}
                ):
                    raise ValueError("Select an interactive owner conversation")
            if event.get("type") != "response_item":
                continue
            payload = event.get("payload", {})
            if (
                payload.get("type") == "function_call"
                and payload.get("name", "").split(".")[-1] == "request_user_input_async"
            ):
                args = json.loads(payload["arguments"])
                calls[payload["call_id"]] = [q["title"] for q in args["questions"]]
                continue
            if payload.get("type") != "message" or payload.get("role") != "user":
                continue
            blocks = payload.get("content", [])
            raw = "\n".join(b["text"] for b in blocks if b.get("type") == "input_text")
            if not raw or raw.lstrip().startswith(
                ("<environment_context>", "# AGENTS.md instructions", "<INSTRUCTIONS>")
            ):
                continue
            pictures = [
                b.get("image_url", "") for b in blocks if b.get("type") == "input_image"
            ]
            pairs = [(raw, raw)]
            if raw.strip().startswith(REPLY):
                pairs = []
                answers = json.loads(
                    raw.strip()
                    .removeprefix(REPLY)
                    .removesuffix("</send_user_message_question_reply>")
                )
                for item in answers:
                    tool, call, slot = json.loads(item["questionItemId"])
                    if (
                        tool != "request_user_input_async"
                        or type(slot) is not int
                        or slot < 0
                        or slot >= len(calls.get(call, []))
                        or calls[call][slot] != item["question"]
                    ):
                        raise ValueError("Cannot verify the question for this reply")
                    answer = item["answer"]
                    pairs.append((answer, item["question"] + "\n" + answer))
            user_words = "\n".join(answer for answer, _ in pairs)
            optout = is_private(user_words)
            if optout and SESSION.search(user_words):
                session_off = True
                withheld.update(row[0] for row in matches)
            elif not optout and RESUME.search(user_words):
                session_off = False
            if optout and PREVIOUS.search(user_words) and prior is not None:
                withheld.add(prior)
            mask = capture_mask(user_words, len(pictures)) if pictures else []
            selective = attachment is not None and any(mask) and not all(mask)
            if (
                session_off
                or (previous_off and FOLLOW.search(user_words))
                or (optout and not selective)
            ):
                withheld.add(lineno)
            previous_off = optout or (previous_off and bool(FOLLOW.search(user_words)))
            prior = lineno
            for answer, context in pairs:
                if quote in answer:
                    if not event.get("timestamp"):
                        raise ValueError("Selected turn has no observation time")
                    matches.append(
                        (lineno, event["timestamp"], context, pictures, answer)
                    )
    if len(matches) != 1:
        raise ValueError(f"Quote must match a single user turn; found {len(matches)}")
    lineno, at, context, pictures, answer = matches[0]
    if lineno in withheld:
        raise ValueError("This turn was excluded from memory")
    image = None
    if attachment is not None:
        if not 1 <= attachment <= len(pictures):
            raise ValueError("Attachment number is outside the selected turn")
        if not capture_mask(answer, len(pictures))[attachment - 1]:
            raise ValueError("The user excluded this attachment from memory")
        header, _, encoded = pictures[attachment - 1].partition(",")
        if not header.startswith("data:image/") or not header.endswith(";base64"):
            raise ValueError(
                "Original attachment bytes are unavailable in this rollout"
            )
        image = decode_image(encoded)
    return book.remember(
        title=title,
        quote=quote,
        source=source or f"{Path(path).name}#L{lineno}",
        context=context,
        at=at,
        image=image,
        replaces=replaces,
    )
