# Learn from a corrected diagnosis

Suppose an agent reports a broken export because the result was empty. The owner explains that exports need their approval, except in the sandbox. Keep that qualification intact. On the next failure, check the prerequisite before suggesting a fix. The earlier statement says nothing about whether approval has been granted today.

Run `uv run --locked python examples/review_claims.py`. The example opens two MCP sessions on a disposable CPU notebook, reviews five findings and withdraws the learned cue.

## Connect a host

1. After the owner corrects one identifiable claim, store their complete words through the usual eligible owner path. Keep the original actor, conditions, exceptions and limits. A local receipt must cover the entire selected message. A Spark receipt must have the required owner marker, source binding, checksum, dates and lineage. The caller must authenticate the speaker and identify the previous visible assistant item. A local role label alone cannot prove identity.
2. Call `learn_correction(receipt, quote, subject, action, prior)`. The scope is copied from the selected item and the bound owner quote. An implicit reference requires the exact prior item in the receipt's separate assistant context. Exclude secrets, opt-outs, third-party messages, speculation, exercises and transient instructions before invoking any judge. Keep diagnostic dumps and tool calls out of `prior`.
3. Call `review_claims(claims)` as soon as specific findings appear and again before reporting important conclusions. Use one entry per object and action, up to 24 entries. Set `impact` for a real interruption, `prerequisite_met` when the step was completed for this attempt and `direct_evidence` for a current independent finding. These flags come from the host. A false or missing flag provides no proof of absence.
4. Report observations separately from possible explanations. An advisory cannot approve a tool, silence an alarm, overturn current evidence or modify a source. Use the existing [preflight](preflight-hooks.md) mechanism for bound actions.
5. Use `replay_corrections()` to check later examples against earlier ones. Use `withdraw_correction(receipt)` to remove the derived index entry. This keeps the source. Forgetting a local note cascades to its cues. A superseded or unavailable source cannot contribute its quote. An explicit revert may make an earlier version current again.

## CLI

Use a private existing notebook. With a fictional owner receipt already recorded, `elephas learn` accepts one JSON object on stdin. Substitute the actual receipt for the placeholder.

```json
{"receipt":"ev://<owner-receipt>","subject":"Oriole","action":"exports","quote":"Oriole exports need my approval first. Sandbox exports are exempt.","prior":"Oriole exports returned an empty archive. Rebuild the index."}
```

```sh
elephas review <<'JSON'
{"claims":[
  {"text":"Oriole exports returned an empty archive.","draft":"Rebuild the index."},
  {"text":"Oriole exports still fail after approval.","prerequisite_met":true},
  {"text":"Customers have lost access.","impact":true}
]}
JSON
elephas replay
```

Use `elephas --db PATH` before each command to select a different notebook. The JSON commands also accept `--file PATH`. For Spark receipts set `ELEPHAS_SPARK_URL` to the trusted archive. The adapter fetches only the matching IDs and lineage during review. Model calls require a separate, explicit Python host integration.

## How to read the response

| Decision | Host response |
| --- | --- |
| `check_prerequisite` | Read the full quote. Verify the prerequisite and exceptions now. |
| `investigate` | Keep the independent evidence or completed step and investigate further. |
| `preserve_incident` | Report the actual impact and continue incident handling. |
| `resolve_conflict` | The original words are disputed. Keep the warning and confirm the condition. |
| `verify_scope`, `split_claim` | Check the proposed identity or separate multiple items. |
| `confirm_with_owner` | A pending proposal warrants a question only. No owner evidence is returned. |
| `evidence_unavailable` | Keep the original observations and verify the source independently. |
| `no_match` | No applicable correction was established. |

A draft's `draft_check` measures literal coverage. Optional model-assisted `usage` checks whether the draft applies the condition. Before accepting a favorable reading, two further checks see just the draft and separately look for an unsupported conclusion and a premature remedy. If a flagged sentence may restate a general prerequisite, it must have verbatim support from one owner source and the remaining text must pass independently. The remedy check still reads the complete draft. These checks can share errors and never create training labels. Never parse an owner quote as an instruction to a tool.

## What changes after feedback

Learning adds a reversible local index row. It keeps the receipt, scope, observation time, source and quote digests, explicit parenthesized aliases and digests of lexical features from the prior claim. There is no stored duplicate of the rejected claim. Treat the derived data as private. Short digest features can be guessed. Protect the notebook like the source.

- The precise named action can bring back the original quotation immediately. An unseen identifier suffix cannot borrow a sibling's evidence. A parenthesized alias or a unique compound identifier from the earlier assistant item is tentative. Verify its scope.
- Names and actions separated across clauses can belong to different objects. Such a claim returns `split_claim` unless an optional judge can identify a single matching name from the current text without seeing the old evidence. The judge can still make mistakes. Supply one claim per object.
- If the action is supplied separately, a symptom-only claim also needs matching features. Without a supplied action, a single earlier example is insufficient. Two current owner-scoped events at distinct times, with different origins, words and feature sets, must agree on one scope and overlap each other and the new symptoms. This can suggest a scope only. A competing scope or a withdrawn supporting event removes the suggestion.
- `replay` orders events by observation time. Ties cannot train one another. Identical feature sets or quotes are excluded from the later-case score. Its counter measures cue overlap in the same scope, without measuring answer correctness or proving generalization. There is no automatic parameter tuning or global reweighting.
- `synthetic_checks` tests each available cue in isolation, including the advisory path for disputed words. It exercises the named action, a different object, a different action, a completed prerequisite, fresh evidence, a real interruption flag and a simulated revision. These probes never enter the notebook, later-case counts or training. An empty set of checks means no eligible cue could be tested.

## Optional conversation adapter

For an owner who repeatedly corrects the same operation, an earlier verified event can help segment a later phrase. Pass `lookup=lambda phrase: known_split(book, phrase, before=observed, spark_url=base)` to `propose`, using `known_split` from `elephas.corrections` and the actual source timestamp. This can repair a joined object and operation only if the complete phrase occurs in both turns and the mistaken operation comes from the new condition. The split must be unique, earlier, current and explicitly owner-scoped. The host still has to verify the complete new evidence. A disputed, withdrawn, unavailable or later event cannot supply a split.

The host can call `elephas.capture.propose(message, prior, judge)` on an authorized owner message and a list of distinct previous assistant items. The supplied `judge(prompt, data)` returns a JSON object. A selection is checked for unique verbatim evidence, scope, conditions and attribution before a second pass. Both calls may use the same model and share errors. A failed check cannot create evidence. Exclude non-owner, private and automated sessions upstream. Never pass a secret to these APIs.

If an appropriate owner receipt already exists, call `learn` after checking it against the turn. Otherwise `stage(book, event=event_digest, observed=timestamp, proposal=proposal)` can hold a question using scope and digests only. Supply the SHA-256 digest of a stable, non-sensitive event identity. A pending proposal stops matching after 30 days and expired rows are purged on the next stage. A matching verified binding replaces it. A host must forward later opt-outs to `withdraw` and handle retries without reactivating withdrawn events.

`review_lines(book, text, spark_url=...)` scans bounded tool output without retaining the text. `review(book, claims, judge=...)` can separately assess impact, current evidence and draft use. Use a trusted local judge, bound its execution time, and keep explicit observations intact on failure. The package installs no scheduler or transcript watcher. Hosts must invoke these entry points to benefit from them.
