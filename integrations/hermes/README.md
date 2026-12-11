# Hermes / Local OpenAI-Compatible Agent Integration

Connect any local agent harness (Hermes, OpenHands, or custom vLLM/Qwen loops) to Elephas via MCP or direct Python API:

### Option A: Standard MCP (`uvx elephas-mcp`)

Add Elephas as a stdio MCP tool server:

```yaml
mcp_servers:
  elephas:
    command: uvx
    args: ["elephas-mcp"]
```

### Option B: Direct Python Anti-Compaction Middleware (0 VRAM)

```python
from pathlib import Path
from elephas.context_pack import build_resume_pack, fold_observations
from elephas.store import Notebook

book = Notebook(Path.home() / ".local/share/elephas/notebook.sqlite")

# 1. Fold bulky tool outputs before feeding history back to the local LLM
folded = fold_observations(book, messages, threshold_chars=3000)

# 2. Recover verified constraints + audit any prose compaction summary
resume = build_resume_pack(book, task=current_task, summary=compacted_summary, token_budget=1200)
```
