# Does a shorter recovery brief still protect the right decision?

[Elephas](../../README.md) · [Run the checks](#reproduction) · [Public dataset history](README.md)

## A reproducible failure

One saved rule, one very long log that happens to match the query, and a checkpoint with four rejected ideas. In v0.5.1 the first search hit could exceed the entire budget. Pins competed for whatever was left. Resume added the checkpoint outside that budget. An agent could get several pages of logs and lose the one decision it was supposed to preserve.

[The test](../../examples/check_budget.py) varies four English and Chinese pins, three log sizes and three budgets (128, 256 and 512). Cases deliberately target this failure. They measure the exact quoted substring and the project's estimated text length. They say nothing about the prevalence of this bug in everyday chats.

| Build | Exact rule present | Brief within estimate | Both |
| --- | ---: | ---: | ---: |
| [v0.5.1 runtime](pressure-before.json) | 12/36 | 0/36 | 0/36 |
| [v0.6.0](pressure-after.json) | 36/36 | 36/36 | 36/36 |

The budget applies to the rendered working set or resume brief. Real tokenizers differ, especially on code. The default MCP diagnostics include structured metadata and can be much larger. Ask for `brief_only=true` to keep the text and drop those diagnostics. Check `deferred` on the full response for evidence that did not fit. A long quote that cannot fit as a whole is omitted in full mode.

## Same number, different instruction

“Keep logs for 30 hours” can look very similar to “Keep logs for 30 days,” and “Archive logs” shares its object with “Delete logs.” For closely matching clauses the auditor compares action-effect verb groups (for example `archive`/`store`/`keep` vs `delete`/`remove`/`purge`/`erase`, `enable`/`allow` vs `disable`/`forbid`, and `send`/`publish` vs `skip`/`omit`, in English and Chinese), explicit and modal negations (kept orthogonal to verb groups), limits, units, frequencies and exceptions. Same-group verb rewrites such as `delete` → `remove` stay quiet, while cross-group flips and unmapped verb substitutions on an otherwise unchanged object route to `needs_review` unless another clause already preserves the rule. When each clause has a single duration, the auditor can also compare units across rewordings that share a number and a content word. A change triggers a request to verify the saved quote. It never edits a rule in response to a summary. Numeric markers also distinguish decimal values and times, including digits next to Chinese characters.

The original 16 pairs remain available [before](meaning-before.json) and [after](meaning-after.json) the v0.6.0 changes. For v0.7.0 we ran the [same expanded script](../../examples/check_meaning.py) against both versions in isolated CPU notebooks. Each rule has one changed instruction and one control.

| Runtime | Changes flagged | Controls flagged |
| --- | ---: | ---: |
| [v0.6.1](meaning-v0.6.1.json) | 18/37 | 1/37 |
| [v0.7.0](meaning-v0.7.0.json) | 37/37 | 0/37 |

The new cases cover omitted actions, negated synonyms, changes of named environment or device, and conditional instructions. A handoff can contain both the correct instruction and a conflicting operation. Compare the individual rows in the JSON files. Run `python examples/check_meaning.py --json` in a checkout with the matching package installed.

These are targeted regression cases designed alongside the checks. The counts do not estimate general accuracy. The missing-action check looks for the same object with a single duration. Scope comparisons recognize a limited set of explicit environments, devices and command patterns. Complex paraphrases, unfamiliar names and implicit changes can escape review. Similar terms can also cause false alarms. Check the proposed tool arguments separately before execution.

Try an invented pair with `uvx elephas-mcp rescue --rule "Retry at most 3 times." --summary "Retry at least 3 times."`. Inspect `audit.needs_review` in the CLI JSON, or `summary_audit.needs_review` in the full MCP resume response. The temporary notebook contains only the supplied rule. Shell history can retain command-line arguments.

## A paired model run

A local Qwen model summarized three segments of a synthetic engineering history in succession. The same 20 questions were then asked under five conditions. We reused the final summary for the candidate. The model, prompts, grading expressions and CPU retrieval settings were held constant. The owner decisions had already been loaded into SQLite. This tests **recovery given saved evidence**. It does not evaluate automatic capture, the host's own compactor, or a million-token session.

| Condition | Passed | Mean input tokens | Median retrieval | Median total | p95 total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tail of history | 8/20 | 15,892 | — | 1,400 ms | 1,895 ms |
| Summary only | 13/20 | 533 | — | 540 ms | 2,906 ms |
| Single FTS query, top 4 | 16/20 | 217 | 0.9 ms | 418 ms | 909 ms |
| Summary + Elephas v0.5.1 | 18/20 | 1,462 | 4.0 ms | 892 ms | 1,445 ms |
| Summary + Elephas v0.6.0 | 19/20 | 1,129 | 5.5 ms | 791 ms | 1,676 ms |
| Complete history | 20/20 | 104,110 | — | 1,387 ms | 1,944 ms |

The new brief used 22.8% fewer prompt tokens than the previous brief in this run. It omits superseded prose and repeated metadata while keeping current quotes and sources. Retrieval and tail latency went up. The model ran serially with a warmable prefix cache, so latency is descriptive only. Times include answer generation and exclude indexing and the three summary calls.

The model run predates the qualifier checks above. The same saved summary still gives the same 20 CPU briefs, apart from checkpoint timestamps. The timings below and above describe the recorded runs.

The one-score gain was a refusal case, `ood_near_tls_24h`. The earlier answer also rejected the false premise but repeated a value penalized by the regex. **Both versions passed 13/14 in-domain questions** and missed `comp_sec_privacy_3`. The Chinese question asked about an encryption rule stored in English. SQLite's lexical search missed it. Try an additional query in the source language or a semantic backend for multilingual notebooks. A single run with 20 fixed questions gives no evidence of a general accuracy gain.

The [baseline report](qwen-before.json) includes the full summary, all answers and grading results. The [candidate report](qwen-after.json) contains the paired 20 answers. The model was `qwen38-flash-next` on an RTX PRO 6000 Blackwell, with thinking disabled, temperature 0 and a 640-token answer cap. The GPU ran the language model. Elephas used CPU SQLite throughout.

## What the memory coprocessor changed

The Chinese query asked for three rules. Compare its [CPU brief](handoff-cpu.json) with the [DGX Spark brief](handoff-gb10.json) by searching for `comp_sec_privacy_3`. CPU retrieval found the telemetry and log rules, then supplied three unrelated records. The GB10 returned the two relevant rules and the English encryption decision. Qwen then correctly named the encryption tool and key policy. Read the [20 GB10-assisted answers](qwen-gb10.json).

| Backend for the same 20 questions | In-domain answers | Out-of-domain answers | Empty query evidence on the 6 unrelated questions | Mean prompt tokens | Median retrieval |
| --- | ---: | ---: | ---: | ---: | ---: |
| SQLite FTS5 | 13/14 | 6/6 | 2/6 | 1,129 | 5.5 ms |
| DGX Spark, Dual-NVFP4 | 14/14 | 6/6 | 5/6 | 964 | 644.7 ms |

For the second row, a separate GB10 prepared the briefs using Nemotron-3.5-Embed-1B-NVFP4 and Nemotron-3.5-Rerank-1B-NVFP4, then the workstation replayed them through the same Qwen endpoint. The JSON total times add the two measured stages and exclude transfer. Other GPU work was running on the Spark. These figures do not describe an idle machine. The CPU brief export was repeated to show evidence and may differ in checkpoint timestamp and timing.

**Retrieval and answering are different tests.** On a separate [small calibration suite](abstention-gb10.json), the NVFP4 reranker at a raw cutoff of −3.73 gave 9/9 text top-1 matches and 12/12 empty results on unrelated text. On the harder handoff set, the question about an unapproved font size still retrieved a print-format decision. The answering model correctly declined to infer a font size. A score of 20/20 here does not establish a universal threshold or production reliability.

## Reproduction

From a checkout with Python 3.11+ and uv, the first four commands need no model.

```sh
uv run --locked python examples/check_budget.py
uv run --locked python examples/check_meaning.py
uv run --locked python examples/replay_compaction.py
uv run --locked python scripts/build_replay.py --check

# New model answers on the same saved summary
uv run --locked python examples/replay_compaction.py --base-url "$BASE_URL" --model "$MODEL" --disable-thinking --out replay.json

# Recreate the complete experiment with fresh summaries
uv run --locked python examples/check_agent_amplification.py --base-url "$BASE_URL" --model "$MODEL" --cpu --disable-thinking --out all.json
```

For the previous implementation, create a detached checkout of `ce83f44` (the v0.5.1 runtime plus documentation changes). On POSIX, after `uv sync --locked`, run `git worktree add --detach ../elephas-before ce83f44` and `PYTHONPATH=../elephas-before .venv/bin/python examples/check_budget.py --json`. Use the same command with `examples/check_meaning.py --json` for the bilingual checks. The old runtime exits nonzero on these regression cases. The model run used the checkout's own `examples/check_agent_amplification.py`. Model outputs and timings can vary.

For the two-machine replay, use [the configured Blackwell environment](../blackwell.md) with Elephas installed. The first two commands run on the GPU host. Transfer the JSON file to the model host for the final command, or use the included `docs/benchmarks/handoff-gb10.json`.

```sh
python examples/check_abstention.py --out abstention.json
python examples/check_handoff_evidence.py --gpu > handoff.json
uv run --locked python examples/replay_compaction.py --prepared handoff.json --base-url "$BASE_URL" --model "$MODEL" --disable-thinking --out gpu-replay.json
```
