# Validation

## Checks you can reproduce

From this checkout:

```sh
uv run python -m unittest discover -s tests -v
uv run fieldnote demo
```

The CPU suite exercises correction races, replayed events, historical and owner-scoped recall, revision pagination, quote provenance, selective attachment consent and original-byte recovery.

On a configured Blackwell device, also run:

```sh
python examples/check_blackwell.py
```

The GPU example gives two images neutral captions and indexes actual pixels. It queries each by scene description, then uses each original as an image query and checks the returned bytes. The test creates a temporary notebook and removes it when finished.

## What was exercised for 0.1.0

| Boundary | Observed result |
| --- | --- |
| GB10 pixel search, public fixture | Both scene descriptions retrieved the expected image first. Both image queries returned the matching original. |
| Selected conversation import | A real native option reply was paired with its actual question, timestamp and owner quote. |
| Independent GPU notebook | Seven phrasings of two real decisions retrieved the correct source first in all seven cases. This small check used four actual owner receipts plus the public demo and an attachment. |
| Existing Spark service | The portable read-only client and the existing CLI returned identical ordered IDs for seven owner-scoped questions. |
| Browser | Chromium on Linux exercised owner search, revision history, original-byte download, adding and correcting a memory. The mobile check used a 390-pixel viewport. |
| Agent boundary | An MCP SDK client initialized a real stdio server, wrote and recalled a quote, checked a non-retention request, and round-tripped an image. |

The private conversations and attachment used in the integration checks are excluded from the distribution. These figures do not establish accuracy on other users' libraries or throughput at scale. The small-notebook check and the existing service use different corpora. Physical mobile devices, non-Blackwell GPU backends and hosted GitHub Actions runs have not been verified in this release.
