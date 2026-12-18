<!-- mcp-name: io.github.roldychn/elephas -->
# Elephas

**Give your agent the last correction, even after the conversation is compressed.**

[Try it in your browser](https://roldychn.github.io/elephas/) · [简体中文](https://github.com/roldychn/elephas/blob/main/README.zh-CN.md) · [Setup](#setup) · [NVIDIA Blackwell (Dual-NVFP4)](https://github.com/roldychn/elephas/blob/main/docs/blackwell.md) · [Reproduce the results](https://github.com/roldychn/elephas/blob/main/docs/benchmarks/recovery.md) · [Report a missed rule](https://github.com/roldychn/elephas/issues/new?template=memory-case.yml)

[![PyPI](https://img.shields.io/pypi/v/elephas-mcp)](https://pypi.org/project/elephas-mcp/)
[![CI](https://github.com/roldychn/elephas/actions/workflows/ci.yml/badge.svg)](https://github.com/roldychn/elephas/actions/workflows/ci.yml)
[![MCP Registry](https://img.shields.io/badge/MCP-Registry-006b56)](https://registry.modelcontextprotocol.io/v0.1/servers/io.github.roldychn%2Felephas/versions/latest)
[![License](https://img.shields.io/badge/license-Apache--2.0-28564d)](https://github.com/roldychn/elephas/blob/main/LICENSE)

You moved backups from **01:00 to 03:15 UTC** and asked to keep **14 daily copies**. Three hours later your agent resumes with “Schedule backups at 01:00 UTC.” What should it trust?

Elephas keeps your exact words, the source and the decision they replaced in local SQLite. It gives Codex, Claude Code and other MCP clients a short recovery brief. Retrieval runs on CPU with no model download. There's an optional Blackwell backend for semantic search and images.

**NVIDIA Blackwell / DGX Spark:** run `Nemotron-3.5-Embed-1B-NVFP4` and `Nemotron-3.5-Rerank-1B-NVFP4` together in **2.62 GiB** allocated VRAM via direct `torch.nn.functional.scaled_mm` (NVFP4 + MXFP8, fused Triton PTX + bit-exact PyTorch fallback, zero vLLM or `trust_remote_code`) — [Blackwell setup](https://github.com/roldychn/elephas/blob/main/docs/blackwell.md) · [GPU kernels](https://github.com/roldychn/elephas/tree/main/elephas/gpu) · [LoCoMo & LongMemEval benchmarks](https://github.com/roldychn/elephas/blob/main/docs/benchmarks/README.md).

After an owner corrects a diagnosis, Elephas can learn search cues from the mistaken claim. Use `review_claims` to check a later finding against the original words and any independent evidence. [Run the two-session example](examples/review_claims.py) or [connect a host](docs/corrections.md).

## Try a broken handoff

With [uv](https://docs.astral.sh/uv/), run this in any folder. The demo creates a temporary notebook and makes no model calls.

```sh
uvx elephas-mcp rescue
```

![The notebook replaces the stale time with 03:15 UTC and restores the 14-copy rule](https://raw.githubusercontent.com/roldychn/elephas/main/docs/try/screen-en.png)

Now try a correct summary. The same audit should find **zero** discrepancies.

```sh
uvx elephas-mcp rescue --summary "Schedule backups at 03:15 UTC. Keep 14 daily copies."
```

**Try [nine handoffs in your browser](https://roldychn.github.io/elephas/)** or download [one HTML file](https://github.com/roldychn/elephas/blob/main/docs/try/index.html) with GitHub’s “Download raw file” button and open it offline. All nine handoffs come from the Python package. [See the implementation](https://github.com/roldychn/elephas/blob/main/elephas/rescue.py).

**Try your own rule.** All the numbers below are right. The handoff still changes the decision.

```sh
uvx elephas-mcp rescue --rule "Keep logs for 30 days." --summary "Keep logs for 30 hours."
```

Look for `VERIFY UNIT` and the original quote. The [bilingual checks](https://github.com/roldychn/elephas/blob/main/docs/benchmarks/recovery.md#same-number-different-instruction) compare near-identical clauses. Paraphrases can slip through. Use invented examples since command lines can end up in shell history.

### What if the handoff drops the action?

```sh
uvx elephas-mcp@0.8.0 rescue --rule "Archive logs after 30 days." --summary "logs: 30 days"
```

Look for `VERIFY ACTION MISSING`. The auditor also flags selected changes to environment, device, and prerequisites. [Review the paired examples and limits](https://github.com/roldychn/elephas/blob/main/docs/benchmarks/recovery.md#same-number-different-instruction).

**Working in two sessions?** Bind rule IDs and a proposed operation to `checkpoint`. If another session changes the decision, `resume` withholds the old plan. Run `preflight` with the original checkpoint ID immediately before acting. It also catches a changed plan or a copy count that went from 1 to 10. [Try it on CPU](https://github.com/roldychn/elephas/blob/main/docs/agents.md#match-a-specific-operation).

**Repeated text shapes on DGX Spark.** Optional CUDA Graph replay lowered median single-query embedding time from 8.16 to 4.83 ms on one GB10. The capture call took 51–72 ms across six cases. Replay is off by default. [Reproduce the 900 paired measurements](https://github.com/roldychn/elephas/blob/main/docs/benchmarks/cuda-graphs.md).

## Setup

Pick one row. For the installers, first run `uv tool install --upgrade elephas-mcp`. Review the changes with `--dry-run --json`. Restart your client and check its hook permissions.

| Client | Start here |
| --- | --- |
| Codex | `elephas install codex --project . --db .elephas/notebook.sqlite --hooks --guide` |
| Claude Code | `claude mcp add elephas -- uvx elephas-mcp` then `elephas install claude-code --guide` |
| Cursor, Cline, Windsurf, Hermes, Antigravity or a local model with an MCP host | Register command `uvx` with args `["elephas-mcp"]`. Use explicit tool calls. [Examples](https://github.com/roldychn/elephas/blob/main/docs/agents.md) |

**First conversation** — ask your agent to save a real project rule with `remember(pinned=true)`, including the exact quote and source. Correct it using `replaces`. In a fresh session ask for the current rule and the receipt. Elephas can only recover evidence you or your client saved.

**Control what gets stored.** A shared notebook is readable by every client pointed at it. Use a separate database per project, keep it out of Git and check what your client sends to its model. Hooks can save the latest request. Archiving tool logs is opt-in. [Setup, privacy and uninstall](https://github.com/roldychn/elephas/blob/main/docs/hooks.md).

## What changed in a real model run?

We fed a local Qwen model three successive chunks of a **synthetic 104k-token engineering history**, then asked 20 fixed questions. The SQLite notebook contained 24 preloaded decisions. Both Elephas versions received the same model-generated summary.

| Context given to Qwen | Graded passes | Mean prompt tokens |
| --- | ---: | ---: |
| Summary alone | 13/20 | 533 |
| Single top-4 search | 16/20 | 217 |
| Summary + Elephas v0.5.1 | 18/20 | 1,462 |
| **Summary + Elephas v0.6.0** | **19/20** | **1,129** |
| Entire history | 20/20 | 104,110 |

The new brief used **22.8% fewer input tokens** than v0.5.1. Both versions got 13/14 in-domain questions right. The extra pass was a refusal that satisfied the grading regex. One Chinese query missed an English rule, and p95 latency rose from 1.45 to 1.68 seconds. This is one run on one model.

**Where a GPU helped.** The optional DGX Spark backend retrieved the missing English decision. Qwen passed 20/20 with those saved briefs and averaged 964 input tokens. Median retrieval took 645 ms on the busy Spark versus 5.5 ms on CPU. [Compare the actual evidence](https://github.com/roldychn/elephas/blob/main/docs/benchmarks/recovery.md#what-the-memory-coprocessor-changed).

A separate regression test forced long logs and checkpoints to compete with pinned rules. **36/36** briefs kept the exact rule within their estimated text budget, up from **0/36**. Check the [answers, timing data and offline grader](https://github.com/roldychn/elephas/blob/main/docs/benchmarks/recovery.md) or the [historical LongMemEval-S and LoCoMo samples](https://github.com/roldychn/elephas/blob/main/docs/benchmarks/README.md).

## Choose the smallest setup that works

- **Small windows** — use `resume(brief_only=true)` for the short text. `context_pack(view="compact")` returns previews with `ev://` handles. Use `fetch_evidence` to inspect the complete quotes. Token budgets are estimates for rendered text.
- **Long sessions** — save `checkpoint` before a handoff. Use `resume` with a summary to look for stale literals and missed rules. Revoke an experiment with `revert_memory`. A conflict is a prompt to verify the decision with its author.
- **Large logs** — `spill_observation` and `expand_observation` recover accepted text in slices. The optional post-tool hook adds a pointer. Custom harnesses can fold older outputs in place with `fold_observations`.
- **Images and semantic search** — use `attach_image`, `find_images` and `original_image`. CPU search uses captions and fingerprints. [NVIDIA Blackwell setup](https://github.com/roldychn/elephas/blob/main/docs/blackwell.md) covers the optional Nemotron Dual-NVFP4 backend, measured at 2.62 GiB allocated on DGX Spark in v0.5.1.

## Help break it

Can you find a summary that preserves every number but changes the meaning? Try a negation, a unit change or an exception. [Share a minimal invented example](https://github.com/roldychn/elephas/issues/new?template=memory-case.yml). Please keep private chats, logs and databases out of reports. [Contribution guide](https://github.com/roldychn/elephas/blob/main/CONTRIBUTING.md).

[Agent guide](https://github.com/roldychn/elephas/blob/main/docs/agents.md) · [Upgrade notes](https://github.com/roldychn/elephas/blob/main/docs/upgrading.md) · [Local agent projects](https://github.com/roldychn) · [Apache 2.0](https://github.com/roldychn/elephas/blob/main/LICENSE) · [Asset credits](https://github.com/roldychn/elephas/blob/main/elephas/assets/CREDITS.txt). NVIDIA weights are distributed separately.
