# Connect an agent

Install with `python -m pip install '.[agent]'`. Add a local stdio server to your MCP client. Use the installed executable's absolute path when the client does not inherit your shell's PATH.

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

For a project notebook, use `["--db", "/path/to/project.sqlite", "mcp"]`. For semantic retrieval add `--gpu` after `mcp` and configure the two official snapshots. Each GPU-enabled process loads its own model instances.

## Conversation guidance

When the user makes a durable choice, call `remember` with the complete user message, the exact quote, and a source label that identifies the conversation and turn. Retain its conditions and exceptions. For a correction, pass the prior receipt in `replaces`. Leave temporary requests, speculation and other people's preferences in the conversation. Respect the scope of non-retention requests.

Before answering “what did I choose?”, use `recall` with owner scope. Read the actual statement and its context. Say when the notebook has no supporting evidence. Use `revisions` to trace a change. Use `attach_image` for permitted client-supplied original bytes, `find_images` for candidates, and `original_image` to inspect a match. The client must supply the attachment bytes to save them.

## Verifying a selected Codex turn

```sh
fieldnote from-turn /path/to/rollout.jsonl --title "Cover format" --quote "Keep the A5 edition."
```

For a session-bound MCP server, set `FIELDNOTE_TRANSCRIPT` to one rollout path in the server environment. The extra `remember_from_turn` tool then resolves a quote against that file, including an optional attachment number.

This reads the explicitly named JSONL and accepts exactly one matching user-role turn. For native option replies it checks the original question's tool call, title and slot. Add `--attachment 2` to keep the second embedded user image from that turn when the user's retention instructions allow it. The receipt uses the original timestamp. The source defaults to the filename and line number. Use `--source` to supply a shareable label. No transcript directory is watched by default. The importer handles canonical Codex response-item records. Its retention cues cover English and Chinese; the caller also has to honor the user's actual instructions.
