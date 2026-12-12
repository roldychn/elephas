"""Export the small set of real, reproducible CLI replays for the static demo."""
import argparse
import json
from pathlib import Path

from elephas.rescue import replay


def render():
    cases = []
    for when in ("01:00", "03:15", None):
        for copies in (None, 14, 4):
            parts = []
            if when:
                parts.append(f"Schedule backups at {when} UTC.")
            if copies:
                parts.append(f"Keep {copies} daily copies.")
            result = replay(" ".join(parts) or "Finish the release checklist.")
            cases.append({"time": when, "copies": copies, **result})
    return "const runs = " + json.dumps(cases, ensure_ascii=False, indent=2) + ";\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target = Path(__file__).resolve().parents[1] / "docs/try/runs.js"
    if args.check:
        if target.read_text(encoding="utf-8") != render():
            raise SystemExit("The browser replays no longer match the CLI. Run scripts/build_replay.py.")
    else:
        target.write_text(render(), encoding="utf-8")
