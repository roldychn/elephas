# Public Academic Benchmarks & Independent Judge Audit (v0.5.1)

[Current recovery test, per-question answers and offline grading](recovery.md)

These are **historical sample results** on public datasets. The JSON files below contain aggregates. The original per-question predictions, individual blind labels and the separate 8k-window implementation were not included in this release. The four-way audit predates the updated LoCoMo Dual-NVFP4 run. Its agreement rate cannot validate that new row. Treat the tables as reported measurements, with no claim of independent replication or a model leaderboard score.

The responder and primary judge was Qwen on an RTX PRO 6000 Blackwell. The LoCoMo GPU row used a DGX Spark with NVFP4 embeddings and NVFP4 reranking. The LongMemEval-S GPU row used a BF16 reranker.

- [`longmemeval-s-results.json`](longmemeval-s-results.json) — Official LongMemEval-S (`n=100`, ~48 real sessions/question, ~108.9k avg prompt tokens, 5 regimes)
- [`locomo-results.json`](locomo-results.json) — Official LoCoMo ACL 2024 (`n=200`, all 10 conversations, 5 categories incl. Adversarial OOD, 5 regimes)
- [`judge-audit.json`](judge-audit.json) — Blind cross-family judge audit (`119/120 = 99.2%`, Cohen's κ = `0.9831`)

---

## 1. Official LongMemEval-S (`n=100`, ~108.9k avg tokens, zero synthetic pooling)

Dataset: [`xiaowu0162/longmemeval-cleaned`](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) (`longmemeval_s_cleaned.json`, `seed=42`, stratified across all 6 official categories: `knowledge-update` 25, `temporal-reasoning` 25, `multi-session` 20, `single-session-user` 15, `single-session-preference` 8, `single-session-assistant` 7; mean **48.0 real sessions / 108,857 tokens** per question).

| Regime (`n=100`, official ~48 sessions/Q) | Overall | Knowledge Upd (25) | Temporal (25) | Multi-Sess (20) | Single User (15) | Pref (8) | Single Asst (7) | Exact Match | Avg Prompt Tokens | Median LLM | Retrieval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `windowed_8k` (8k small-model ceiling) | **19.0%** (19/100) | 24.0% | 28.0% | 10.0% | 13.3% | 12.5% | 14.3% | 10.0% | 6,235 | 718 ms | — |
| `naive_top3_rag` (flat FTS5 top-3) | **71.0%** (71/100) | 80.0% | 60.0% | 40.0% | **100.0%** | 75.0% | **100.0%** | 47.0% | **1,085** | **424 ms** | 2.4 ms |
| `elephas_gb10_nvfp4` (Tier-2 GB10, 3-pair chunks, strict `-3.68`) | **71.0%** (71/100) | 72.0% | **76.0%** | 45.0% | **100.0%** | 37.5% | **100.0%** | 48.0% | 1,561 (**-98.6%**) | 459 ms (**15.6×**) | 6,177 ms\* |
| **`elephas_cpu` (Tier-0, 0 GiB VRAM, 1-pair chunks, BM25-RRF)** | **76.0%** (76/100) | **88.0%** | 72.0% | 45.0% | **100.0%** | 75.0% | 85.7% | 48.0% | **2,227 (-98.0%)** | **560 ms (12.8×)** | **6.9 ms** |
| `full_haystack` (109k full context ceiling) | **81.0%** (81/100) | 80.0% | **80.0%** | **60.0%** | **100.0%** | **87.5%** | **100.0%** | 50.0% | 108,857 | 7,173 ms | — |

\*Tier-2 GB10 retrieval latency on 109k LongMemEval-S was measured while another GPU tenant (`SANA-Video 2.5`, 57.7 GiB) shared the GB10 unified memory; warm idle GB10 query latency is `31.2 ms` (`docs/validation.md`).

### Honest mechanism analysis (why Tier-0 CPU outscored Tier-2 GB10 on LongMemEval-S)
- **What worked remarkably well**:
  - Compared to an 8k small-model sliding window (`19.0%`), **`elephas_cpu` (`0 GiB VRAM`) achieves `4.0×` higher accuracy (`76.0%`) while using `64%` fewer tokens (`2,227` vs `6,235`)**.
  - Compared to stuffing all 108,857 tokens (`81.0%`, `7.17 s/turn`), **`elephas_cpu` recovers 94% of full-context accuracy at `48.9×` fewer tokens and `12.8×` faster inference**, and actually **beats 109k full context on `knowledge-update` (`88.0%` vs `80.0%`)** by removing distractor noise around updated facts.
- **Where Tier-2 GB10 lost points on LongMemEval-S (reported transparently)**:
  - On LongMemEval-S, `elephas_gb10_nvfp4` matched `100%` on `single-session-user` & `single-session-assistant` and **beat CPU on `temporal-reasoning` (`76.0%` vs `72.0%`)** at `30%` fewer tokens (`1,561` vs `2,227`), **but dropped on `single-session-preference` (`3/8` vs `6/8`) and `knowledge-update` (`18/25` vs `22/25`)**.
  - Two differences that may explain the result were (1) to keep 9,256-chunk indexing under 12 minutes, `gb10-extract` used coarser `--gb10-group-pairs 3` chunks (truncating long 3-pair blocks at 3,000 chars vs 1-pair chunks in `elephas_cpu`), and (2) Elephas's strict OOD calibration gate (`min_rerank_logit=-3.68`) intentionally prunes indirect/vague preference cues that lack literal overlap with open-ended recommendation prompts ("any suggestions for my commute?").
  - Conversely, on **LoCoMo** below—where CPU and GB10 Dual-NVFP4 used **identical 2-turn chunking**—Tier-2 GB10 Dual-NVFP4 beat Tier-0 CPU by **`+7.5 pp`** (`63.0%` vs `55.5%`) and naive RAG by **`+15.0 pp`** (`48.0% → 63.0%`).

---

## 2. Official LoCoMo (ACL 2024 Snap Research, `n=200`, identical chunking across tiers)

Dataset: [`snap-research/locomo`](https://github.com/snap-research/locomo) (`locomo10.json`, `seed=42`, 40 questions × 5 official categories across all 10 multi-session conversations; mean **21,723 prompt tokens**). Both `elephas_cpu` and `elephas_gb10_nvfp4` indexed identical 2-turn chunks.

| Regime (`n=200`, all 5 categories) | Overall | Single-Hop (40) | Temporal (40) | Multi-Hop (40) | Open-Domain (40) | Adversarial OOD (40) | Mean F1 (Cat 1–4) | Avg Tokens | Median LLM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `windowed_8k` (8k small-model ceiling) | **41.0%** (82/200) | 45.0% | 27.5% | 12.5% | 25.0% | **95.0%** | 0.0929 | 6,993 | 539 ms |
| `naive_top3_rag` (flat FTS5 top-3) | **48.0%** (96/200) | 65.0% | 55.0% | 15.0% | 17.5% | 87.5% | 0.1349 | **455** | **236 ms** |
| **`elephas_cpu` (Tier-0, 0 GiB VRAM)** | **55.5%** (111/200) | 72.5% | 55.0% | 25.0% | 30.0% | **95.0%** | 0.1393 | **1,054 (-95.1%)** | **296 ms (2.4×)** |
| **`elephas_gb10_nvfp4` (Tier-2 GB10 Dual-NVFP4, 2.6 GiB)** | **63.0%** (126/200) | **77.5%** | **70.0%** | **42.5%** | **35.0%** | 90.0% | **0.1731** | **1,056 (-95.1%)** | **294 ms (2.5×)** |
| `full_haystack` (22k full context ceiling) | **69.0%** (138/200) | 90.0% | 70.0% | 52.5% | 40.0% | 92.5% | 0.1863 | 21,723 | 724 ms |

### Key takeaways & honest boundaries on LoCoMo
- **Clean monotonic tier progression**: `windowed_8k` (`41.0%`) → `naive_top3_rag` (`48.0%`) → **`elephas_cpu` (`55.5%`, `+7.5 pp` over RAG)** → **`elephas_gb10_nvfp4` Dual-NVFP4 (`63.0%`, `+15.0 pp` over RAG, `+7.5 pp` over CPU, `2.3×` faster retrieval than BF16 reranking at `2.62 GiB` combined VRAM and `20.6×` fewer tokens!)**.
- **Where full 22k context still leads**: on casual conversational `multi-hop` questions (`52.5%` vs `42.5%`) that depend on pronoun chains spread across 5+ social turns ("How many tournaments has Nate joined?"), single-pass retrieval still misses unlinked implicit mentions when the entire 22k dialogue already fits easily in a frontier window. Elephas's strongest advantage appears when context exceeds small-model windows (`8k`), triggers lossy `/compact` cycles, or grows past `100k+` tokens.

---

## 3. Blind comparison of judges on the v0.5.0 sample

The [v0.5.0 audit](judge-audit.json) covers four retrieval regimes per dataset, including the BF16 reranker on GB10. Its [sampling procedure](../../scripts/audit_predictions.py) compares a second judge with `qwen38-flash-next`, which both answered questions and graded non-exact answers. The v0.5.1 [LoCoMo results](locomo-results.json) come from a later run with a different reranker. The repository contains no new blind audit for those predictions.

1. **Deterministic grading first**: `48.3%` (`193/400`) of LongMemEval-S answers and `39.5%` (`316/800`) of LoCoMo answers (all 160 adversarial questions + 156 exact normalized matches) required **zero LLM judging**.
2. **Blind cross-family audit of LLM-judged items**: we randomly sampled **120 non-exact LLM-judged items** (15 per regime × 4 regimes × 2 datasets, `seed=42`), stripped both `regime` and `primary_judge`, and graded every item blindly with a separate frontier model family (**Gemini**):
   - **LoCoMo (`n=60` blind)**: **`59/60` agree (`98.3%`), Cohen's κ = `0.9645`**
   - **LongMemEval-S (`n=60` blind)**: **`60/60` agree (`100.0%`), Cohen's κ = `1.0000`**
   - **Combined (`n=120` blind)**: **`119/120` agree (`99.2%`), Cohen's κ = `0.9831`**
   - The two judges agreed on all 60 sampled Elephas answers. The single disagreement involved a partial multi-hop answer in `full_haystack`. Agreement on a sample cannot rule out shared bias or establish answer accuracy.

---

## Run a new evaluation

Download the two datasets linked above and set `LME` and `LOCOMO` to the JSON file paths. Set `BASE_URL` and `MODEL` for a compatible endpoint with enough context. The commands below save both aggregates and individual predictions outside the repository. The model receives dataset content. Check the dataset terms before sharing any predictions.

```sh
test -f "$LME" && test -f "$LOCOMO" || exit 1
results=$(mktemp -d)
echo "$results"

uv run --locked python examples/check_longmemeval.py \
  --data "$LME" --limit 100 --seed 42 \
  --base-url "$BASE_URL" --model "$MODEL" --disable-thinking \
  --regimes full_haystack,naive_top3_rag,elephas_cpu \
  --out "$results/lme.json" --predictions-out "$results/lme-answers.json"

uv run --locked python examples/check_locomo.py \
  --data "$LOCOMO" --limit 200 --seed 42 \
  --base-url "$BASE_URL" --model "$MODEL" --disable-thinking \
  --out "$results/locomo.json" --predictions-out "$results/locomo-answers.json"
```

For a new comparison using the [current GPU backend](../blackwell.md), prepare packs on the GPU host using the same datasets, limits and seed. The three-pair setting matches the historical LongMemEval-S chunk size. The current default reranker differs from the historical BF16 run.

```sh
packs=$(mktemp -d)
echo "$packs"
python examples/check_locomo.py --mode gb10-extract --data "$LOCOMO" \
  --limit 200 --seed 42 --gb10-out "$packs/locomo-gpu.json"
python examples/check_longmemeval.py --mode gb10-extract --data "$LME" \
  --limit 100 --seed 42 --gb10-group-pairs 3 --gb10-out "$packs/lme-gpu.json"
```

Copy both pack files to the model host. Repeat the evaluation commands with a fresh output directory and append `--gb10-packs /path/to/lme-gpu.json` or `--gb10-packs /path/to/locomo-gpu.json` respectively.
