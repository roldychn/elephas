# Fieldnote

[简体中文](README.zh-CN.md) · [Agent tools](docs/agents.md) · [Blackwell GPU setup](docs/blackwell.md)

Fieldnote is a local multimodal memory notebook for **NVIDIA DGX Spark, RTX Spark and other Blackwell GPUs**. Give it a meeting decision or a photo. Later, search for the words you remember or describe what you saw. Every hit opens its source quote or original file, and a corrected decision keeps its history.

**Choose your device.** [DGX Spark and Linux RTX](docs/blackwell.md#dgx-spark-and-linux-workstations) · [RTX Spark on Windows Arm64](docs/blackwell.md#rtx-spark-on-windows-11-arm64) · [Other Blackwell devices](docs/blackwell.md#choose-your-machine)

The GPU backend reads NVIDIA’s **Nemotron-3.5-Embed-1B-NVFP4** checkpoint directly for both text and pixels. **Nemotron-3.5-Rerank-1B-BF16** reranks text. The Linux walkthrough has been exercised on GB10 and RTX PRO 6000 Blackwell. RTX Spark has a native Windows installation path and a checkpoint-free kernel check. Its physical-device run is pending. [Hardware results](docs/validation.md)

![Fieldnote's working demo with a library of editorial decisions and a NASA flight portrait](docs/blackwell-notebook.webp)

[Watch the seven-second walkthrough](docs/walkthrough.webp)

## Run on your GPU

After following the setup for your device, run these commands in the same Python environment.

```sh
fieldnote doctor --check
fieldnote demo --gpu
```

Once the demo is running, open `http://127.0.0.1:7341` in your browser. Under **Images**, search for `orange flight suit`. In the **Flight portrait** result, click **Download original** to save the photo.

## Preview on CPU

From the repository root, using Python 3.11 or newer and [uv](https://docs.astral.sh/uv/):

```sh
uv run fieldnote demo
```

Open **http://127.0.0.1:7341**. Search **print**, open **Cover print format**, and follow the revision back from A5 to A4. In **Images**, open **Flight portrait** and download the original. Drop it into **Search by image** to find it again. The fictional editorial project lives in its own demo notebook.

With pip, run `python -m pip install .` inside a virtual environment, then `fieldnote demo`. The default install runs on CPU, without API keys or a model download.

## Use your own notebook

```sh
fieldnote serve
fieldnote remember --title "Cover format" --source "Print meeting" --quote "Use A5 for the cover."
fieldnote recall "cover" --scope owner
```

- **Keep the evidence.** Pass `--source-file minutes.txt` to verify the quote against a UTF-8 source passage. For a real Codex conversation, `from-turn` can verify a selected quote against the user-role event and pair an option reply with its original question.
- **Correct a decision.** Choose **Revise memory** in the browser, or run `fieldnote revise RECEIPT --title … --source … --quote …`. The old receipt stays readable. Use `fieldnote history RECEIPT` for the chain or `fieldnote recall "cover" --as-of 2025-05-08T23:59:59Z` to search what was current at a date. Use the actual observation date when importing older evidence.
- **Keep a photograph.** Attach a PNG, JPEG or WebP in the browser, or add `--image photo.png` to a write. `fieldnote original RECEIPT output.png` returns the exact stored bytes. CPU search uses captions for text queries and a perceptual hash for image queries.
- **Let your agent do the writing.** The optional MCP server accepts quoted decisions, corrections and attachments. The agent selects reusable turns in context and checks the retrieved evidence before answering. [Connect an agent](docs/agents.md)
- **Search the pixels.** The optional NVIDIA backend uses one official NVFP4 encoder for text and images and a BF16 text reranker. It supports text-to-image and image-to-image retrieval with the same originals. [Run on Blackwell](docs/blackwell.md)

## Storage and scope

The notebook server listens on `127.0.0.1`. Core notebook operations and fonts are local. `FIELDNOTE_HOME` selects the data directory. The default is `~/.local/share/fieldnote`. Use `fieldnote --db /path/to/notebook.sqlite serve` for a specific notebook. To back it up, stop its writers or use the SQLite backup API. `fieldnote forget-chain RECEIPT` removes the full revision chain and every original no other memory references. Existing backups have their own lifecycle.

Manual and MCP entries attribute words to the supplied source. A literal quote check confirms the span. An agent's choice of speaker and source remains a trust boundary. Someone with local access to the notebook can read its contents. This release targets personal collections. GPU search scans the eligible vectors in memory.

An existing Spark RAG deployment can also be queried explicitly, read-only. Set `FIELDNOTE_SPARK_URL` and run `fieldnote recall "which format did I choose?" --spark --scope owner`. The server must confirm the owner scope. Local notebooks and the demo use their own store.

## Verify a checkout

```sh
uv run python -m unittest discover -s tests -v
```

The suite covers exact source spans, speaker scope, concurrent corrections, historical queries, attachment retention, and original-byte retrieval. [Validation and limits](docs/validation.md)

Fieldnote code uses the [Apache License 2.0](LICENSE). The photograph and fonts have [separate credits and licenses](fieldnote/assets/CREDITS.txt). NVIDIA distributes its model weights separately.
