"""Run six retrieval cases against an isolated, loopback-only Fieldnote GPU server."""

import argparse
import base64
import json
import re
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from importlib.resources import files
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


@contextmanager
def server(db):
    command = [
        sys.executable,
        "-m",
        "fieldnote",
        "--db",
        str(db),
        "serve",
        "--gpu",
        "--port",
        "0",
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as proc:
        try:
            for line in proc.stdout:
                address = re.search(r"http://127\.0\.0\.1:\d+", line)
                if address:
                    yield address.group()
                    return
            raise RuntimeError(f"GPU server exited during startup ({proc.wait()})")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()


def request(url, payload=None, *, raw=False):
    body = None if payload is None else json.dumps(payload).encode()
    with urlopen(
        Request(url, data=body, headers={"Content-Type": "application/json"}),
        timeout=180,
    ) as res:
        data = res.read()
    return data if raw else json.loads(data)


def run(base, rounds):
    originals = [
        files("fieldnote").joinpath("assets/astronaut.png").read_bytes(),
        (Path(__file__).resolve().parents[1] / "docs/notebook.png").read_bytes(),
    ]
    captions = [
        "Portrait of a woman in an orange space suit",
        "A screenshot of a notebook website with a search bar and navigation",
    ]
    cases = []
    originals_verified = 0
    for i, (blob, caption) in enumerate(zip(originals, captions, strict=True)):
        picture = {"image_b64": base64.b64encode(blob).decode()}
        uid = request(
            base + "/api/notes",
            dict(
                title="Reference",
                quote=f"Attachment {i + 1}",
                role="reference",
                source="Public example",
                **picture,
            ),
        )["id"]
        if request(f"{base}/api/notes/{uid}/image", raw=True) != blob:
            raise ValueError("Recovered original differs from its source")
        originals_verified += 1
        cases.append(
            (
                f"scene_{i + 1}",
                "/api/notes?" + urlencode({"scope": "images", "q": caption}),
                None,
                uid,
            )
        )
        cases.append((f"image_{i + 1}", "/api/similar", picture, uid))
    for name, title, quote, query in [
        (
            "paper",
            "Issue size",
            "Keep the A5 pocket edition.",
            "Which paper size did we choose?",
        ),
        (
            "binding",
            "Binding",
            "Use a saddle stitch for the first issue.",
            "How are the pages fastened?",
        ),
    ]:
        uid = request(
            base + "/api/notes", dict(title=title, quote=quote, source="Print meeting")
        )["id"]
        cases.append(
            (name, "/api/notes?" + urlencode({"scope": "owner", "q": query}), None, uid)
        )

    first_ms = {}
    readings = {name: [] for name, *_ in cases}
    for iteration in range(rounds + 1):
        for name, path, payload, expected in cases:
            start = time.perf_counter()
            hits = request(base + path, payload)
            elapsed = (time.perf_counter() - start) * 1000
            if not hits or hits[0]["id"] != expected:
                raise ValueError(f"Wrong top result for {name} in round {iteration}")
            if iteration:
                readings[name].append(round(elapsed, 1))
            else:
                first_ms[name] = round(elapsed, 1)
    return {
        "top1_unique_cases": len(cases),
        "exact_originals": originals_verified,
        "first_ms": first_ms,
        "warm_rounds": rounds,
        "warm_ms": readings,
        "warm_median_ms": {
            name: statistics.median(vals) for name, vals in readings.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    rounds = parser.parse_args().rounds
    if rounds < 1:
        parser.error("--rounds must be positive")
    started = time.perf_counter()
    with (
        tempfile.TemporaryDirectory() as tmp,
        server(Path(tmp) / "check.sqlite") as base,
    ):
        info = request(base + "/api/info")
        if info["engine"] != "Nemotron NVFP4":
            raise RuntimeError(f"Unexpected engine {info['engine']}")
        startup_s = round(time.perf_counter() - started, 2)
        result = run(base, rounds)
        result.update(
            startup_s=startup_s,
            runtime=info.get("gpu"),
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
