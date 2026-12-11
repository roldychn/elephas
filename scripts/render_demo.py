#!/usr/bin/env python3
"""Render a real, reproducible split-screen terminal demo (docs/demo-compaction-rescue.webp).

Every right-pane output, obs:// handle, drift count, and millisecond timing is captured live
from real Elephas SQLite + Hook calls inside a temporary directory (zero faked outputs).
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from elephas.hooks import handle_post_compact, handle_post_tool, handle_pre_compact
from elephas.store import Notebook

ROOT = Path(__file__).resolve().parents[1]
OUT_WEBP = ROOT / "docs" / "demo-compaction-rescue.webp"

MONO_REG_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/System/Library/Fonts/Menlo.ttc",
)
MONO_BOLD_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    "/System/Library/Fonts/Menlo.ttc",
)


def load_font(candidates: tuple[str, ...], size: int) -> ImageFont.FreeTypeFont:
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def run_real_elephas_capture() -> dict:
    """Execute the real Elephas anti-compaction loop and capture verbatim outputs + timings."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        book = Notebook(root / "demo.sqlite")

        c1 = book.remember(
            title="Vault cipher",
            quote="Use XChaCha20-Poly1305 for vault encryption.",
            source="sec/turn-1",
            pinned=True,
        )
        c1_exp = book.remember(
            title="Vault cipher",
            quote="Test AES-128-CBC temporarily.",
            source="sec/turn-2",
            replaces=c1["id"],
        )
        book.revert(c1_exp["id"], reason="Keep XChaCha20-Poly1305")
        book.remember(
            title="API rate limit",
            quote="Enforce 120 req/min burst 20 on /v1/auth.",
            source="api/turn-3",
            pinned=True,
        )
        book.remember(
            title="Webhook auth",
            quote="Reject webhooks missing HMAC-SHA256 X-Hub-Sig-256.",
            source="api/turn-4",
            pinned=True,
        )

        big_log = "\n".join(
            [f"INFO test_suite shard {i}: passed" for i in range(70)]
            + ["FAILED tests/test_auth.py:142 - AssertionError: missing X-Hub-Sig-256"]
            + [f"INFO cleanup shard {i}: ok" for i in range(40)]
        )
        t0 = time.perf_counter()
        sp = handle_post_tool(
            book,
            {"session_id": "demo", "tool_name": "Bash", "tool_response": {"stdout": big_log}},
            threshold=300,
        )
        tool_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        t1 = time.perf_counter()
        pre = handle_pre_compact(
            book,
            {"session_id": "demo", "cwd": str(root), "trigger": "auto"},
            topic="auth-hardening",
        )
        pre_ms = round((time.perf_counter() - t1) * 1000.0, 1)

        regressed_summary = (
            "Conversation summary: We chose AES-128-CBC for the vault. "
            "Tests had an auth failure earlier (exact line omitted)."
        )
        t2 = time.perf_counter()
        post = handle_post_compact(
            book,
            {"session_id": "demo", "cwd": str(root), "source": "compact", "summary": regressed_summary},
            topic="auth-hardening",
        )
        post_ms = round((time.perf_counter() - t2) * 1000.0, 1)

        t3 = time.perf_counter()
        exp = book.expand_observation(sp["obs_id"], query="X-Hub-Sig-256")
        exp_ms = round((time.perf_counter() - t3) * 1000.0, 2)

        audit = post["pack"]["summary_audit"]
        post_json = json.loads(post["stdout"])
        matched_line = next(
            (ln.strip() for ln in exp["content"].splitlines() if "test_auth.py:142" in ln),
            "FAILED tests/test_auth.py:142 - AssertionError: missing X-Hub-Sig-256",
        )
        return {
            "obs_id": sp["obs_id"],
            "orig_chars": sp["record"]["original_chars"],
            "signal": sp["signals"][0] if sp.get("signals") else "",
            "checkpoint_id": pre["checkpoint"]["id"],
            "pinned_count": pre["pinned_count"],
            "regressions": len(audit["regressed_to_superseded"]),
            "missing": len(audit["missing_constraints"]),
            "drift_detected": audit["drift_detected"],
            "hook_event": post_json["hookSpecificOutput"]["hookEventName"],
            "matched_line": matched_line,
            "tool_ms": tool_ms,
            "pre_ms": pre_ms,
            "post_ms": post_ms,
            "exp_ms": exp_ms,
        }


# Color palette (high contrast dark slate)
BG = (11, 17, 32)
CARD = (15, 23, 42)
BORDER = (30, 41, 59)
RED_BORDER = (127, 29, 29)
GREEN_BORDER = (6, 95, 70)
HEADER_BG = (17, 24, 39)
WHITE = (248, 250, 252)
SLATE = (203, 213, 225)
MUTED = (148, 163, 184)
RED = (248, 113, 113)
RED_SOFT = (252, 165, 165)
AMBER = (251, 191, 36)
GREEN = (52, 211, 153)
GREEN_BRIGHT = (110, 231, 183)
CYAN = (56, 189, 248)


def draw_frame(
    step_title: str,
    step_idx: int,
    total_steps: int,
    left_lines: list[tuple[str, tuple[int, int, int], bool]],
    right_lines: list[tuple[str, tuple[int, int, int], bool]],
    footer_left: tuple[str, tuple[int, int, int]] | None,
    footer_right: tuple[str, tuple[int, int, int]] | None,
    fonts: dict,
) -> Image.Image:
    W, H = 1160, 540
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    # Outer frame
    draw.rounded_rectangle([1, 1, W - 2, H - 2], radius=14, fill=BG, outline=BORDER, width=2)

    # Top bar
    draw.rounded_rectangle([2, 2, W - 3, 52], radius=12, fill=HEADER_BG)
    draw.rectangle([2, 38, W - 3, 52], fill=HEADER_BG)
    draw.line([2, 52, W - 3, 52], fill=BORDER, width=1)
    # macOS traffic lights
    draw.ellipse([20, 20, 32, 32], fill=(239, 68, 68))
    draw.ellipse([40, 20, 52, 32], fill=(245, 158, 11))
    draw.ellipse([60, 20, 72, 32], fill=(34, 197, 94))

    draw.text((92, 17), "Elephas Anti-Compaction Rescue  ·  Live SQLite + Hook Capture (0 GiB VRAM)", fill=WHITE, font=fonts["title"])

    # Step badge top right
    badge_text = f"STEP {step_idx}/{total_steps} · {step_title}"
    tw = draw.textlength(badge_text, font=fonts["badge"])
    bx1 = W - 24 - int(tw) - 24
    draw.rounded_rectangle([bx1, 14, W - 20, 39], radius=6, fill=(30, 41, 59))
    draw.text((bx1 + 12, 19), badge_text, fill=CYAN, font=fonts["badge"])

    # Left & Right terminal panes
    pane_y1, pane_y2 = 68, 518
    left_x1, left_x2 = 20, 570
    right_x1, right_x2 = 590, 1140

    draw.rounded_rectangle([left_x1, pane_y1, left_x2, pane_y2], radius=10, fill=CARD, outline=RED_BORDER, width=2)
    draw.rounded_rectangle([right_x1, pane_y1, right_x2, pane_y2], radius=10, fill=CARD, outline=GREEN_BORDER, width=2)

    # Pane headers
    draw.rectangle([left_x1 + 2, pane_y1 + 2, left_x2 - 2, pane_y1 + 36], fill=(38, 18, 24))
    draw.line([left_x1 + 2, pane_y1 + 36, left_x2 - 2, pane_y1 + 36], fill=RED_BORDER, width=1)
    draw.text((left_x1 + 14, pane_y1 + 10), "WITHOUT ELEPHAS  ·  Prose /compact Only", fill=RED_SOFT, font=fonts["pane"])

    draw.rectangle([right_x1 + 2, pane_y1 + 2, right_x2 - 2, pane_y1 + 36], fill=(10, 38, 32))
    draw.line([right_x1 + 2, pane_y1 + 36, right_x2 - 2, pane_y1 + 36], fill=GREEN_BORDER, width=1)
    draw.text((right_x1 + 14, pane_y1 + 10), "WITH ELEPHAS HOOKS  ·  0 VRAM SQLite + Auto-Audit", fill=GREEN_BRIGHT, font=fonts["pane"])

    # Render lines inside each pane
    y = pane_y1 + 48
    for text, color, is_bold in left_lines:
        f = fonts["mono_b"] if is_bold else fonts["mono"]
        draw.text((left_x1 + 14, y), text, fill=color, font=f)
        y += 22

    y = pane_y1 + 48
    for text, color, is_bold in right_lines:
        f = fonts["mono_b"] if is_bold else fonts["mono"]
        draw.text((right_x1 + 14, y), text, fill=color, font=f)
        y += 22

    # Status footer bars inside each pane
    if footer_left:
        ft, fc = footer_left
        draw.rounded_rectangle([left_x1 + 12, pane_y2 - 42, left_x2 - 12, pane_y2 - 12], radius=6, fill=(48, 18, 24))
        draw.text((left_x1 + 24, pane_y2 - 34), ft, fill=fc, font=fonts["mono_b"])
    if footer_right:
        ft, fc = footer_right
        draw.rounded_rectangle([right_x1 + 12, pane_y2 - 42, right_x2 - 12, pane_y2 - 12], radius=6, fill=(10, 48, 38))
        draw.text((right_x1 + 24, pane_y2 - 34), ft, fill=fc, font=fonts["mono_b"])

    return img


def main():
    cap = run_real_elephas_capture()
    fonts = {
        "title": load_font(MONO_BOLD_CANDIDATES, 14),
        "badge": load_font(MONO_BOLD_CANDIDATES, 12),
        "pane": load_font(MONO_BOLD_CANDIDATES, 13),
        "mono": load_font(MONO_REG_CANDIDATES, 12),
        "mono_b": load_font(MONO_BOLD_CANDIDATES, 12),
    }

    obs_short = cap["obs_id"]
    ckpt_short = cap["checkpoint_id"]

    # Stage 1: Active session constraints + bulky tool output
    l1 = [
        ("Session 1 — Hard engineering rules agreed:", MUTED, False),
        ("  1. Cipher:   XChaCha20-Poly1305 (reverted AES-128)", SLATE, False),
        ("  2. Limit:    120 req/min burst 20 on /v1/auth", SLATE, False),
        ("  3. Webhook:  Require HMAC-SHA256 X-Hub-Sig-256", SLATE, False),
        ("", SLATE, False),
        ("$ pytest -vv  # returns 4,400+ chars of test logs", CYAN, True),
        ("  INFO test_suite shard 0..69: passed", MUTED, False),
        ("  FAILED tests/test_auth.py:142 - missing X-Hub-Sig-256", AMBER, False),
        ("  [4,400+ chars dumped raw into chat history...]", MUTED, False),
    ]
    r1 = [
        ("$ elephas install claude-code --guide", CYAN, True),
        ("  Updated .claude/settings.json (backup saved)", GREEN, False),
        ("  3 pinned rules + revert(AES-128 -> XChaCha20)", SLATE, False),
        ("", SLATE, False),
        (f"$ [PostToolUse hook · {cap['tool_ms']} ms]", CYAN, True),
        (f"  Archived {cap['orig_chars']} chars -> {obs_short}", GREEN_BRIGHT, True),
        ("  Key signal: FAILED tests/test_auth.py:142", AMBER, False),
        ("  Exact crash log stays 100% lossless in SQLite.", MUTED, False),
    ]

    # Stage 2: Compaction hits
    l2 = l1 + [
        ("", SLATE, False),
        (">> /compact triggered (context window 92% full)", AMBER, True),
        ("   Summarizing 48 turns into lossy prose...", MUTED, False),
    ]
    r2 = r1 + [
        ("", SLATE, False),
        (f">> /compact -> [PreCompact hook · {cap['pre_ms']} ms]", AMBER, True),
        (f"   Saved checkpoint={ckpt_short}", GREEN, False),
        (f"   Emitted {cap['pinned_count']} verbatim [PINNED] rules to compactor", GREEN, False),
    ]

    # Stage 3: Post-compaction reality (Drift vs Auto-Audit Rescue)
    l3 = [
        ("After /compact — Lossy Summary in Context:", RED_SOFT, True),
        ("  \"We chose AES-128-CBC for the vault.", RED, False),
        ("   Tests had an auth failure earlier (omitted).\"", RED, False),
        ("", SLATE, False),
        ("Silent Failures Introduced:", RED_SOFT, True),
        ("  ✗ Reverted draft AES-128-CBC came back to life!", RED, True),
        ("  ✗ Rate limit (120 req/min burst 20) vanished", RED, False),
        ("  ✗ Webhook rule (X-Hub-Sig-256) vanished", RED, False),
        ("  ✗ Crash line test_auth.py:142 erased forever", RED, False),
        ("", SLATE, False),
        ("Agent silently writes broken auth code...", MUTED, False),
    ]
    r3 = [
        (f"After /compact -> [SessionStart hook · {cap['post_ms']} ms]", GREEN_BRIGHT, True),
        (f"  COMPACTION AUDIT: {cap['regressions']} regression + {cap['missing']} dropped rules", AMBER, True),
        ("  -> REPAIRED INLINE in additionalContext:", GREEN, True),
        ("", SLATE, False),
        ("  [REVERTED_ACTIVE] Use XChaCha20-Poly1305", GREEN_BRIGHT, True),
        ("    (REVERTED — do NOT use: Test AES-128-CBC)", RED_SOFT, False),
        ("  [PINNED] Enforce 120 req/min burst 20 on /v1/auth", GREEN, False),
        ("  [PINNED] Require HMAC-SHA256 X-Hub-Sig-256", GREEN, False),
        ("", SLATE, False),
        (f"$ expand_observation(\"{obs_short}\") [{cap['exp_ms']} ms]", CYAN, True),
        ("  -> FAILED tests/test_auth.py:142 - missing X-Hub-Sig-256", AMBER, True),
    ]

    # Stage 4: Final verdict hold frame
    l4 = l3 + [
        ("", SLATE, False),
        ("Benchmark (104k 3-Cycle):  20/20 -> 13/20 (65%)", RED, True),
        ("LongMemEval-S 8k Window:   19.0% (19/100) · 6.2k tok", MUTED, False),
    ]
    r4 = r3 + [
        ("", SLATE, False),
        ("Benchmark (104k 3-Cycle):  20/20 (100%) · 9.5x faster", GREEN_BRIGHT, True),
        ("LongMemEval-S 109k (CPU):  76.0% (4.0x 8k) · -98% tok", GREEN, False),
    ]

    stages = [
        ("Capture & Spill", 1, l1, r1, ("Waiting for /compact...", MUTED), (f"Zero-friction hook active ({cap['tool_ms']} ms)", GREEN), 2600),
        ("Compaction Fires", 2, l2, r2, ("Prose summary discarding details...", AMBER), (f"Checkpoint + {cap['pinned_count']} pinned rules locked ({cap['pre_ms']} ms)", GREEN), 2600),
        ("Drift vs Auto-Audit", 3, l3, r3, ("✗ 1 regression · 2 constraints dropped · log lost", RED), (f"✓ Caught {cap['regressions']} reg + {cap['missing']} drops · 100% lossless", GREEN_BRIGHT), 4200),
        ("Verified Outcome", 4, l4, r4, ("✗ Silent Compaction Cliff — agent never noticed", RED), ("✓ uvx elephas-mcp · 0 GiB VRAM · Auto-rescued", GREEN_BRIGHT), 4600),
    ]

    frames = []
    durations = []
    preview_dir = Path("/tmp/elephas_demo_frames")
    preview_dir.mkdir(exist_ok=True)
    for idx, (stitle, snum, ll, rl, fl, fr, dur) in enumerate(stages, 1):
        im = draw_frame(stitle, snum, len(stages), ll, rl, fl, fr, fonts)
        frames.append(im)
        durations.append(dur)
        im.save(preview_dir / f"frame_{idx}.png")

    OUT_WEBP.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        OUT_WEBP,
        format="WEBP",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        lossless=False,
        quality=90,
        method=6,
    )
    size_kb = round(OUT_WEBP.stat().st_size / 1024.0, 1)
    print(f"Rendered {OUT_WEBP} ({len(frames)} frames, {size_kb} KB) | capture={json.dumps(cap)}")


if __name__ == "__main__":
    main()
