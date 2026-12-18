# Connect an agent to Elephas

[简体中文](agents.zh-CN.md) · [Blackwell runtime](blackwell.md)

The agent decides what belongs in long-term memory. Elephas stores the evidence and lets a later session retrieve it. Clients that should share memory must point to the same notebook on the machine running Elephas.

When a later finding contradicts an earlier owner correction, [review that individual claim](corrections.md) before finalizing the report. A broad initial search may not contain the object or operation yet.

## Local stdio clients

From the checkout, install with `uv tool install --python 3.12 ".[agent]"`, or run `python -m pip install ".[agent]"` in an active virtual environment. For Codex, run `codex mcp add elephas -- elephas mcp` and start a new session. For hosts that use an MCP JSON config, the equivalent entry is:

```json
{
  "mcpServers": {
    "elephas": {
      "command": "elephas",
      "args": ["mcp"]
    }
  }
}
```

Use the absolute path to the installed executable if your host starts outside the installation environment. Set `args` to `["--db", "/path/to/project.sqlite", "mcp"]` for a project-specific notebook. To inspect that same database in the browser, run `elephas --db /path/to/project.sqlite serve`.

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

## Check a handoff before acting

Use a dedicated local notebook. In the example below, replace `$RULE_ID` with a local receipt from `remember`. Use the same notebook in both sessions.

```sh
elephas --db project.sqlite checkpoint --topic logs --goal "Review archive" --receipt "$RULE_ID"
elephas --db project.sqlite resume logs --topic logs --json
elephas --db project.sqlite verify "$RULE_ID"
```

Pass `--receipt` once per dependency (up to 50). For MCP, use `checkpoint(..., receipts=[...])` then `check_revisions(receipts=[...])`. The HTTP checkpoint resource also accepts `receipts`. Receipts can be bare IDs or `ev://` handles. Unrelated writes leave the checkpoint intact. If a dependency is unavailable, replaced, reverted, or contested, `resume` returns `checkpoint: null` and `revision_check.ok: false`. Inspect `revision_check.items`, fetch the current evidence, then create a new checkpoint after reviewing it. With no explicit dependencies, `revision_check` is null. Existing checkpoints cannot infer dependencies retroactively.

`verify` prints JSON. Exit 0 means all supplied versions checked out, exit 2 means review is required. Stop on any nonzero result. A version check is a snapshot, never permission to run a tool. The host still has to compare the proposed operation, target and arguments with the current user instruction before it acts.

### Match a specific operation

Use a disposable directory for this example. The first check passes. The second returns `action_changed` and exit code 2. Neither check prints anything on paper.

```sh
RULE_ID=$(elephas --db project.sqlite remember --title "Print preview" --quote "Preview one copy." --source demo)
PLAN=$(printf '%s\n' '{"tool":"preview","arguments":{"copies":1}}' |
  elephas --db project.sqlite checkpoint --topic print --goal "Check the preview" \
    --receipt "$RULE_ID" --action-file -)
printf '%s\n' '{"tool":"preview","arguments":{"copies":1}}' |
  elephas --db project.sqlite preflight --topic print --checkpoint-id "$PLAN" --action-file -
printf '%s\n' '{"tool":"preview","arguments":{"copies":10}}' |
  elephas --db project.sqlite preflight --topic print --checkpoint-id "$PLAN" --action-file -
```

Keep the ID from the original checkpoint. Looking up a replacement ID just before dispatch defeats the plan check. Pass the proposed operation as `{"tool": "...", "arguments": {...}}`. Include the destination, working directory, environment and any other effective parameters that matter. Key order is ignored. Types, array order and each value matter. Use only non-secret arguments. Elephas stores a SHA-256 digest of the canonical action alongside the checkpoint, while the goal, next step and other ordinary checkpoint fields remain readable. A digest can be guessed for low-entropy inputs. Do not put secrets or private instructions in any of these fields.

Use MCP `checkpoint(..., action=...)` then `preflight(topic, checkpoint_id, action)`, or POST to `/api/checkpoints` then `/api/preflight` on the local notebook server. Check `ok` before proceeding. Missing evidence, a new plan for the same topic or a changed action requires review. A checkpoint with no bound action returns `unbound`. Ordinary tasks have no automatic interception. To check one selected call automatically, see [Codex and Hermes pre-tool hooks](preflight-hooks.md).

A Python host can use `elephas.preflight.guarded_call(book, topic, checkpoint_id, action, dispatch)` to recheck and pass the same copied arguments to its own trusted `dispatch(tool, arguments)`. A mismatch raises `PermissionError` before dispatch. A check cannot grant permission, prove that a plan follows the quoted decision, or lock an external service between verification and execution. Enforce the host's normal permission and concurrency controls.

### Existing Spark RAG services

An optional adapter supports the source-bound owner receipt format in [spark.py](../elephas/spark.py). Set `ELEPHAS_SPARK_URL` to a trusted compatible service. Use `elephas recall "your query" --spark --scope owner --json` to locate a receipt, then `elephas verify --spark "$OWNER_RECEIPT" --summary-file -` to read a handoff on stdin. Omit the file option for a version check alone. Only the selected IDs and a request for lineage go to the batch evidence endpoint. The handoff stays on this machine. The result excludes evidence text. A fresh version can still require review if the quote is missing, ambiguous or contradicted. The adapter does not copy Spark records into the local notebook. Keep remote IDs separate from SQLite checkpoint IDs.

Pass `--spark-receipt` (MCP `spark_receipts`) to bind up to 50 remote owner handles alongside any local `--receipt` entries. Spark status is always read live, even for a historical local resume. Missing configuration or a failed check withholds the plan. The execution check reads the local plan again after the remote call. Automatic compaction keeps the ID of an explicitly bound action or remote plan until an explicit checkpoint replaces it.

For an option supplied with its original `QuestionContext:` record, use `elephas verify --spark "$OWNER_RECEIPT" --choice-file -` with a single JSON object such as `{"question":"Which draft?","answer":"The blue draft."}` on stdin. Both stored fields must match. A bare contextual answer cannot pass a summary audit on its own. The result verifies the pair only. It cannot resolve what an ambiguous phrase meant.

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

Install Elephas and its `agent` and `models` extras in the prepared GPU environment on Spark. A stdio MCP client can launch the remote command through SSH. On the Spark, make an executable launcher with the paths to your installation and pinned snapshots. Keep stdout available for MCP protocol messages. [Checkpoint paths and GPU checks](blackwell.md)

```sh
#!/bin/sh
set -eu
export ELEPHAS_EMBED_DIR="/path/to/embed/74be9a95780080480b909a4ee4a1d3a70a63d09f"
export ELEPHAS_RERANK_DIR="/path/to/reranker/0f4b9b908e6ea0ae6669e9158672f899ef9fb307"
exec /path/to/venv/bin/elephas --db "$HOME/elephas.sqlite" mcp --gpu
```

For example, save this as `~/.local/bin/elephas-agent` and run `chmod +x ~/.local/bin/elephas-agent` on Spark. In the workstation's Codex configuration, use your SSH host alias in place of `my-spark`. This example allows time for cold model loading.

```toml
[mcp_servers.elephas]
command = "ssh"
args = ["-T", "-o", "BatchMode=yes", "my-spark", ".local/bin/elephas-agent"]
startup_timeout_sec = 120
tool_timeout_sec = 180
```

For an agent on the GPU machine itself, configure its command as the local launcher. Each running GPU-enabled MCP server loads its own model instances. Clients opening the same SQLite file on Spark share its records.

## Verifying a selected Codex turn

```sh
elephas from-turn /path/to/rollout.jsonl --title "Cover format" --quote "Keep the A5 edition."
```

For a session-bound MCP server, set `ELEPHAS_TRANSCRIPT` to one rollout path in the server environment. The extra `remember_from_turn` tool then resolves a quote against that file, including an optional attachment number.

This reads the explicitly named JSONL and accepts exactly one matching user-role turn. For native option replies it checks the original question's tool call, title and slot. Add `--attachment 2` to keep the second embedded user image from that turn when the user's retention instructions allow it. The receipt uses the original timestamp. The source defaults to the filename and line number. Use `--source` to supply a shareable label. No transcript directory is watched by default. The importer handles canonical Codex response-item records. Its retention cues cover English and Chinese; the caller also has to honor the user's actual instructions.

## Epistemic metadata and calibrated abstention (v0.3.0)

Every `recall` and `find_images` result now carries machine-readable trust cues alongside the original SQLite fields:

- `recorded_at`: ISO 8601 UTC timestamp matching `at`.
- `status` is `current`, `superseded` or `reverted`. A dated query uses the state at that time. Look for `contested_belief` before acting on a current quote.
- `match_mode`: `"gpu_rerank"`, `"gpu_multimodal"`, `"fts5"`, or `"fingerprint"`.
- `relevance`: `"high"`, `"medium"`, `"low"`, or `"lexical"` (CPU FTS5).
- `rerank_logit` / `cosine`: raw Nemotron scores when running with `--gpu`.
- `cautions`: explicit risk flags such as `["superseded_revision"]`, `["reference_not_owner_decision"]`, or `["low_confidence_match"]`.

In GPU mode, Elephas scores every text candidate (including single-note libraries) with `Nemotron-3.5-Rerank-1B-NVFP4` (default; `Nemotron-3.5-Rerank-1B-BF16` remains supported for CPU hybrid offload) and prunes candidates below `ELEPHAS_RERANK_MIN_LOGIT` (default `-3.73` for NVFP4, `-3.68` for BF16) and images below `ELEPHAS_IMAGE_MIN_COSINE` (default `0.20`). When no candidate clears the gate, `recall` / `find_images` returns `[]` cleanly so the agent tells the user what is missing rather than fabricating from irrelevant notes. Pass `allow_low_confidence=true` (or CLI `--allow-low-confidence`) only when you explicitly want borderline candidates.

`remember` rejects both explicit user opt-outs and injected system/automation wrappers (`<heartbeat>`, `<automation...>`, `<system-reminder>`, `<environment_context>`, `# AGENTS.md instructions`).

## Pairing a local OpenAI-compatible agent with a Spark memory plane

When a workstation GPU is mostly occupied by a local LLM server (vLLM, SGLang, llama.cpp), run Elephas on a second Blackwell machine such as DGX Spark and connect over SSH MCP or a loopback SSH tunnel (`ssh -N -L 7341:127.0.0.1:7341 user@spark-host`). This keeps ~100% of the inference GPU's VRAM free for the local model while cutting multi-session prompt size from tens of thousands of tokens down to only the threshold-verified decisions needed for the current turn. Reproduce the three-way long-context comparison with `examples/check_agent_amplification.py`.

If you already run an HTTP Spark RAG service, `elephas recall "<query>" --spark --scope owner --json` supports `--history` and `--allow-low-confidence` and returns the structured `{scope, abstained, retrieval_confidence, epistemic_guidance, chunks}` payload.

## Anti-compaction workflow across Claude Code, Codex, Antigravity, and local models

Small windows can request `resume(task="...", token_budget=512, brief_only=true)`. The default response includes full diagnostics. Inspect `context_pack.deferred` for receipts outside the budget. Use `fetch_evidence` to recover the quotes. For a supplied summary, inspect `summary_audit.needs_review`. When the surrounding words match, Elephas can flag a changed action group (for example `archive` vs `delete`, `send` vs `skip`, or an unmapped verb swap on the same object), negation, limit, duration, frequency or exception. Same-group verb rewrites such as `delete` to `remove` stay quiet. Each warning includes `changed_qualifiers`, the original quote and its source. These are review hints. Heavy paraphrases and scope changes can escape detection, and benign unmapped verb swaps on otherwise identical clauses can prompt a conservative review hint.

| Tool / CLI | Purpose |
| --- | --- |
| `remember(..., pinned=true)` / `elephas remember --pin` | Mark a standing hard constraint so `context_pack` and `resume` keep it active even when a later turn omits its keywords. Revisions inherit `pinned` automatically. |
| `context_pack(query, token_budget=1200)` / `elephas pack` | Decompose compound multi-constraint queries into sub-facets, resolve `CURRENT` vs `SUPERSEDED` revision diffs, include standing `pinned` constraints within `token_budget`, and abstain cleanly (`abstained=true`) on OOD. |
| `checkpoint(topic, goal, next_step, rejected)` / `elephas checkpoint` | Persist a structured state capsule (including rejected dead-ends) right before `/compact` or a session handoff. |
| `resume(task, topic, summary=...)` / `elephas resume` | Re-hydrate after compaction: combines latest `checkpoint`, `context_pack`, matching `image_receipts`, and an automatic `summary_audit` that flags dropped constraints or regressions to superseded values in `summary`. |

### Claude Code (`PreCompact` / `SessionStart` pattern)

See [Codex and Claude Code hooks](hooks.md). Tool output archiving requires `--archive-tools` and may store sensitive text.

Register Elephas with `claude mcp add elephas -- uvx elephas-mcp` (or `elephas mcp` from a local install) (or pass `["--db", "/path/to/project.sqlite", "mcp", "--gpu"]`). Add to `CLAUDE.md`:

> Before `/compact` or ending a long phase, call `checkpoint` with the active goal, next step, and rejected approaches, and store any new standing rules with `remember(..., pinned=true)`. Right after compaction or in a fresh session, call `resume(task=..., topic=..., summary=<compacted summary>)` and apply any `COMPACTION DRIFT REPAIRS` before editing.

### Antigravity, Codex, and local OpenAI-compatible agents

Any MCP host can connect to the same SQLite notebook (locally on CPU with zero VRAM, or on a remote DGX Spark over SSH MCP) so decisions made in Codex or Antigravity stay immediately verifiable in Claude Code or a local vLLM/Qwen agent without replaying 100k tokens of raw chat logs. For constrained 8k–16k local models, set `token_budget=512`–`900` on `context_pack` / `resume`.
