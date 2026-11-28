# Connect an agent to Fieldnote

[简体中文](agents.zh-CN.md) · [Blackwell runtime](blackwell.md)

The agent decides what belongs in long-term memory. Fieldnote stores the evidence and lets a later session retrieve it. Clients that should share memory must point to the same notebook on the machine running Fieldnote.

## Local stdio clients

From the checkout, install with `uv tool install --python 3.12 ".[agent]"`, or run `python -m pip install ".[agent]"` in an active virtual environment. For Codex, run `codex mcp add fieldnote -- fieldnote mcp` and start a new session. For hosts that use an MCP JSON config, the equivalent entry is:

```json
{
  "mcpServers": {
    "fieldnote": {
      "command": "fieldnote",
      "args": ["mcp"]
    }
  }
}
```

Use the absolute path to the installed executable if your host starts outside the installation environment. Set `args` to `["--db", "/path/to/project.sqlite", "mcp"]` for a project-specific notebook. To inspect that same database in the browser, run `fieldnote --db /path/to/project.sqlite serve`.

Native Windows Arm64 users should prepare OpenSSL before installing the agent extra. [Windows Arm64 setup](blackwell.md#rtx-spark-on-windows-11-arm64)

## What to call during a conversation

| When | MCP tool | What the agent supplies or checks |
| --- | --- | --- |
| The user makes a reusable decision | `remember` | Supply `title`, the complete user `message`, an exact `quote` with its conditions, and a `source` identifying the session and turn. The returned `id` identifies this record. |
| The user corrects a decision | `remember` | Pass the new words and the previous ID in `replaces`. If you only have the topic, use `recall` to find and verify the earlier decision first. |
| A new session asks what was decided | `recall` | Supply `query`. The default `owner_only=true` searches current user records. Check the quote, context and source before answering. Use `as_of` for a historical date. |
| The user asks what changed | `revisions` | Pass the `receipt` ID. Read the decisions in order, with each source. |
| An in-scope attachment arrives | `attach_image` | The host supplies the original bytes as `image_base64`, plus `title`, `description` and `source`. A Telegram adapter, for example, must fetch the authorized attachment before calling the tool. |
| The user asks for an earlier photo | `find_images` → `original_image` | Search with `description`, then pass a matching row's `id` as `receipt`. Inspect the returned image before identifying it. CPU searches captions. GPU mode also searches pixels. |

Keep temporary experiments, other people's preferences and material the user asked to exclude in the current conversation. If the retrieved evidence does not answer the question, say what is missing. Clients on a TUI, phone or messaging app can use the same notebook through their agent host. Capture depends on which messages and attachment bytes the host passes to the tools.

## A decision across two sessions

In the first conversation, the user chooses A4 for print. The agent records it and receives an ID. When the user changes the print edition to A5, the next `remember` call looks like this. Substitute the real ID returned by the earlier call.

```json
{
  "title": "Print format",
  "message": "Use A5 for print. Keep the PDF at A4.",
  "quote": "Use A5 for print. Keep the PDF at A4.",
  "source": "Print review / turn 3",
  "replaces": "<earlier receipt ID>"
}
```

In a fresh conversation, `recall` with `{"query": "print format", "owner_only": true}` returns that quote and source. The agent now has evidence for both the print size and the PDF exception. To run the complete exchange against real MCP processes in a temporary directory:

```sh
uv run --locked --extra agent python examples/agent_memory.py
```

## Workstation agent with a GPU server on Spark

Install Fieldnote and its `agent` and `models` extras in the prepared GPU environment on Spark. A stdio MCP client can launch the remote command through SSH. On the Spark, make an executable launcher with the paths to your installation and pinned snapshots. Keep stdout available for MCP protocol messages. [Checkpoint paths and GPU checks](blackwell.md)

```sh
#!/bin/sh
set -eu
export FIELDNOTE_EMBED_DIR="/path/to/embed/74be9a95780080480b909a4ee4a1d3a70a63d09f"
export FIELDNOTE_RERANK_DIR="/path/to/reranker/3beced21c39e9b7749480654af0a73fa9b343d4d"
exec /path/to/venv/bin/fieldnote --db "$HOME/fieldnote.sqlite" mcp --gpu
```

For example, save this as `~/.local/bin/fieldnote-agent` and run `chmod +x ~/.local/bin/fieldnote-agent` on Spark. In the workstation's Codex configuration, use your SSH host alias in place of `my-spark`. This example allows time for cold model loading.

```toml
[mcp_servers.fieldnote]
command = "ssh"
args = ["-T", "-o", "BatchMode=yes", "my-spark", ".local/bin/fieldnote-agent"]
startup_timeout_sec = 120
tool_timeout_sec = 180
```

For an agent on the GPU machine itself, configure its command as the local launcher. Each running GPU-enabled MCP server loads its own model instances. Clients opening the same SQLite file on Spark share its records.

## Verifying a selected Codex turn

```sh
fieldnote from-turn /path/to/rollout.jsonl --title "Cover format" --quote "Keep the A5 edition."
```

For a session-bound MCP server, set `FIELDNOTE_TRANSCRIPT` to one rollout path in the server environment. The extra `remember_from_turn` tool then resolves a quote against that file, including an optional attachment number.

This reads the explicitly named JSONL and accepts exactly one matching user-role turn. For native option replies it checks the original question's tool call, title and slot. Add `--attachment 2` to keep the second embedded user image from that turn when the user's retention instructions allow it. The receipt uses the original timestamp. The source defaults to the filename and line number. Use `--source` to supply a shareable label. No transcript directory is watched by default. The importer handles canonical Codex response-item records. Its retention cues cover English and Chinese; the caller also has to honor the user's actual instructions.
