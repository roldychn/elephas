# Fieldnote

[简体中文](README.zh-CN.md) · [Agent integration](docs/agents.md) · [Blackwell setup](docs/blackwell.md)

Fieldnote is a local multimodal RAG for **agents**. It gives an agent tools to carry decisions and images from one conversation into the next. When you ask what you decided, the agent can retrieve your exact words, their source and any later correction. When you ask for a photo, it can return the original file. The tools run over MCP on a workstation or an NVIDIA DGX Spark.

## Give your agent a memory

For example, tell your agent **“Use A4 for the print edition.”** Later, say **“Use A5 for print. Keep the PDF at A4.”** In a fresh conversation, ask **“What size did we settle on for print?”**

An agent using Fieldnote saves the original decision with `remember`, links the correction to it, then calls `recall` from the new conversation. It can answer **“A5 for print. The PDF stays A4.”** The returned quote and source turn let you verify both parts. If you ask what changed, `revisions` gives it the earlier A4 decision too.

### Connect Codex

From a source checkout, install the MCP server and register it with Codex. The text-memory workflow runs locally on CPU.

For native Windows Arm64, prepare the [OpenSSL build dependency](docs/blackwell.md#rtx-spark-on-windows-11-arm64) first.

```sh
uv tool install --python 3.12 ".[agent]"
codex mcp add fieldnote -- fieldnote mcp
```

Start a new Codex session. Add this to your agent instructions so it knows when to use the tools:

> Keep reusable decisions and preferences in Fieldnote with my exact words, their conditions and the source turn. Link corrections to the earlier record. When I ask what I chose, look it up and check the quote before answering. Respect requests to keep something out of memory.

For an executable version of the print example, run `uv run --locked --extra agent python examples/agent_memory.py`. It opens two MCP sessions against one temporary database, so you can inspect the result without writing to your own notebook. Other stdio clients can launch the same server. [Client configuration, tool arguments and shared Spark setup](docs/agents.md)

## Give your agent image recall on Blackwell

If you share a photo with your agent, the host can pass the permitted attachment bytes to `attach_image`. In a later conversation, ask **“Can you find the portrait with the orange flight suit?”** The agent calls `find_images` with that description and `original_image` with the matching receipt to inspect or return the photo.

GPU mode searches image pixels and text with one official **Nemotron-3.5-Embed-1B-NVFP4** encoder. The official **Nemotron-3.5-Rerank-1B-BF16** model reranks text candidates. CPU mode searches image captions. Install the GPU runtime and checkpoints on the machine where the MCP server will run, then launch `fieldnote mcp --gpu` through your client. A workstation client can also launch the server on a headless Spark over SSH.

[DGX Spark and Linux RTX](docs/blackwell.md#dgx-spark-and-linux-workstations) · [RTX Spark on Windows Arm64](docs/blackwell.md#rtx-spark-on-windows-11-arm64) · [Other Blackwell devices](docs/blackwell.md#choose-your-machine) · [Hardware results](docs/validation.md)

## Inspect what the agent saved

Run `fieldnote serve` and open `http://127.0.0.1:7341` to browse the default notebook. If the agent uses `--db`, give the browser server the same path on the same machine. You can inspect a quote, compare revisions or download a stored image.

![Fieldnote’s browser view showing the matching flight portrait, its source and the original download](docs/blackwell-notebook.webp)

To explore a separate sample notebook, run `fieldnote demo` or `fieldnote demo --gpu` in a configured GPU environment. Under **Images**, search for `orange flight suit`. In the **Flight portrait** result, click **Download original**. [Watch the walkthrough](docs/walkthrough.webp)

## Storage and scope

Text, images and revisions live in SQLite. The default path is `~/.local/share/fieldnote/notebook.sqlite`. Set `FIELDNOTE_HOME` to change the directory. Back up with the SQLite backup API or stop writers before copying the file. `fieldnote forget-chain RECEIPT` removes the revision chain and originals with no remaining references. Prior backups have their own lifecycle.

The MCP client supplies the speaker, source and complete user message. Fieldnote checks that the saved quote occurs in that message. For a stronger source check, `remember_from_turn` can verify the user role and recover the original question from an explicitly configured Codex transcript. Retrieval returns candidates for the agent to check against the question. This release targets personal collections and scans the eligible vectors in memory.

An existing Spark RAG service can also be queried through the read-only CLI adapter. Set `FIELDNOTE_SPARK_URL` and run `fieldnote recall "which format did I choose?" --spark --scope owner`.

## Verify a checkout

```sh
uv run --locked python -m unittest discover -s tests -v
uv run --locked --extra agent python examples/agent_memory.py
```

Fieldnote code uses the [Apache License 2.0](LICENSE). The photograph and fonts have [separate credits and licenses](fieldnote/assets/CREDITS.txt). NVIDIA distributes its model weights separately.
