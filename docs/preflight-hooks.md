# Bind one upcoming tool call

A host can intercept **one named tool in one session**. The hook does nothing for other sessions and other tools. This is opt-in. Creating a checkpoint alone never activates a hook.

1. Install a handler in the host, confirm that it runs, and choose one local notebook shared by the CLI and that handler. Use the same trusted `ELEPHAS_SPARK_URL` when binding remote decisions.
2. Save the plan with a local or Spark receipt and its exact non-secret action. Keep the returned ID. Review the plan against the original user instruction.
3. Use `bind` immediately before the selected tool is due. Supply the same action on stdin and confirm a successful result. A mismatch at execution keeps the binding in place. After the first matching check the hook removes it and returns no permission directive. Normal host permissions still apply. A host can later reject a matched operation, or the tool itself can fail. Bind again before a retry.

## Codex

Merge the following entry into your user `hooks.json`, preserving all existing handlers. Replace the two paths with trusted absolute paths. Use a user-controlled directory outside the project. [Review and trust the hook in Codex](https://developers.openai.com/codex/hooks/#review-and-trust-hooks) with `/hooks` or the app's hook settings. An untrusted or disabled hook does not run.

```json
{
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "*",
        "hooks": [
          {
            "type": "command",
            "command": "/absolute/path/to/elephas --db /absolute/path/to/project.sqlite guard --host codex",
            "timeout": 15
          }
        ]
      }
    ]
  }
}
```

In a shell with `CODEX_THREAD_ID` for the intended session, use the following example with a real local `RULE_ID`. Use `--session-id` if the host does not export its session ID. Bind from the session working directory or supply its absolute path with `--cwd`. The CLI checks the directory reported by the hook in addition to `tool_name` and the full `tool_input`.

```sh
DB=/absolute/path/to/project.sqlite
action='{"tool":"Bash","arguments":{"command":"pwd"}}'
PLAN=$(printf '%s\n' "$action" | elephas --db "$DB" checkpoint \
  --topic location --goal "Verify the working directory" --receipt "$RULE_ID" --action-file -)
printf '%s\n' "$action" | elephas --db "$DB" bind \
  --host codex --checkpoint-id "$PLAN" --action-file -
```

This example expects the host to report `Bash` with exactly `{"command":"pwd"}`. Use the real host payload, including any extra argument fields. The next matching invocation gets checked. A different command through the same session's Bash tool is blocked while the binding is active. To cancel, use a separate trusted shell with the original session ID.

```sh
elephas --db "$DB" unbind --host codex --session-id "$SESSION" \
  --tool Bash --checkpoint-id "$PLAN"
```

## Hermes

Register a `pre_tool_call` callback from an enabled local plugin. The example assumes the plugin has access to the Elephas Python package. The session ID must come from the runtime. Choose the notebook path and trusted backend in host configuration. Hermes supplies the tool's `args`. Include any working directory that affects the operation in those arguments.

```python
from pathlib import Path
from elephas.guard import hook_response

DB = Path("/absolute/path/to/project.sqlite")

def check(tool_name, args, session_id="", **kwargs):
    event = {"session_id": session_id, "tool_name": tool_name, "args": args}
    return hook_response(DB, "hermes", event) or None

def register(ctx):
    ctx.register_hook("pre_tool_call", check)
```

Use the checkpoint and binding commands above with `--host hermes` at binding time, and substitute the Hermes tool name and arguments. The CLI reads `HERMES_SESSION_ID` by default. If the agent's terminal is remote, the CLI and hook still need access to the same local files. Test in an isolated session before relying on the integration.

## Scope and limits

Bindings live beside the notebook under `.<filename>.guards/`. Each scope uses a hash of the host, session and exact tool name. The empty marker carries only a checkpoint ID, a directory digest and a unique generation in its name. Moving a notebook or using a different path can leave the original binding behind. Keep the hook and CLI pointed at the same location.

Each binding checks one invocation. It cannot intercept calls through a different tool, unknown sessions or paths the host does not expose to hooks. It is not a security boundary against an actor who can edit the notebook or disable the hook. Use the host's own access controls. Never bind secrets. The host may log tool arguments independently of Elephas.
