# Help an agent keep a promise

A small failing example is a useful first contribution. Start with a fictional rule, change it once and write the wrong handoff. Tell us which words the next agent needs to see. We welcome [cases in English or Chinese](https://github.com/roldychn/elephas/issues/new?template=memory-case.yml). Do not submit private transcripts, screenshots of real work, credentials or SQLite files.

Good first experiments include changing a unit without changing the number, introducing an exception or asking about an English rule in a different language. State whether you expect a warning, the original quote or an abstention. Include a correct summary as a control.

Try your pair in an isolated notebook. Keep real data out of shell history.

```sh
uv run --locked elephas rescue --rule "Keep logs for 30 days." --summary "Keep logs for 30 hours." --json
```

To submit a minimal regression test, add the rule, the changed summary and a correct control to `examples/check_meaning.py`. Include the observed warning or missed change.

## Test a change

```sh
uv run --locked elephas rescue
uv run --locked python -m unittest discover -s tests -v
uv run --locked python examples/agent_memory.py
uv run --locked python examples/review_claims.py
uv run --locked python examples/check_budget.py
uv run --locked python examples/check_meaning.py
uv run --locked python examples/replay_compaction.py
uv run --locked python scripts/build_replay.py --check
```

The CPU path requires Python 3.11+ and SQLite FTS5. The two GPU packer tests require a Blackwell GPU, PyTorch, Triton and `ELEPHAS_TEST_NVFP4=1`. The browser demo is one self-contained HTML file. Edit `docs/try/template.html`, `style.css` or `replay.js` in that directory. If replay behavior or assets change, regenerate the nine examples with `uv run --locked python scripts/build_replay.py` and inspect the differences. Open `docs/try/index.html` in a browser to test both languages offline. For example, append `?lang=zh&case=5` to open the correct summary in Chinese.

For quality claims, share a fixed input set, the baseline, the change, all failures and resource costs. Avoid adding special cases for evaluation prompts. Keep examples synthetic or use public data with its original attribution.
