# GAPS.md — Honest audit

*Written 2026-06-15 at commit `9923c3a` after a full read. Ordered by severity. Each item ends with a fix scoped small enough for a single focused session.*

**Status as of 2026-07-23: the remediation plan (Phases 1, 2, 4) is complete** (commits `9315c86`..`567adc7`, all on `master`, CI green). That closed #1, #2, #3, #5, #12, and produced the new finding #13 — it did **not** touch #4, #6, #7, #8 (partially), #9, #10, #11, which remain open below and are not blocking. "Phases done" means the plan is finished, not that the audit is clean — see each item for what's actually still outstanding:
- **Phase 1** (hardening): #3 fixed (storage caches), #8 partially fixed (26→37 test cases), #5 fixed (CI added, and later repaired — see #10-adjacent packaging note below).
- **Phase 2** (retrieval tuning): #2's follow-up resolved — `rerank_candidates` tuned, and #13 opened with the real finding: the cross-encoder, not the retrieval knobs, is the recall ceiling. Confirmed end-to-end with a null-result re-baseline (65/65).
- **Phase 4** (budget guard, done *before* the funded run rather than after): #12 fixed — cost pre-flight + partial-run banner, so the first funded run won't silently truncate.
- **"Phase 3"** is a pre-existing term in this repo (`docs/phases/PHASE3_*.md`) for the eval-target-passing exercise on the Anthropic provider, not a step in this plan — it remains blocked on API credits and was not attempted this cycle.
- **Bonus, not planned:** CI's first-ever run failed (`ModuleNotFoundError: No module named 'citesage'` — no `[build-system]` in `pyproject.toml`, so `uv sync` never installed the project). Fixed same session (`44f261a`); confirmed green on the next push.

**Update 2026-09-19 — fixed since that plan:** #7 (dead code), #9 (3 of 4 items), #10 (doc/config drift), and #6 (retry consolidation). **Still open:** #4, #8 (partially), #9 (BM25 pickle → JSON; `/health` credential bit), #11, #13.

---

## 1. ~~Eval is non-deterministic~~ — FIXED 2026-06-15

**What it was:** Two identical back-to-back Ollama eval runs (same code, data, config) produced accuracy 64.6% vs 58.5%, decline recall 70% vs 60%. Nothing pinned sampling: `OllamaLLM.invoke()` passed no options dict, so temperature/seed were model defaults across all four LLM roles (generator, relevance grader, citation judge, eval grader). Randomness compounded.

**Fix shipped:** `OllamaLLM.invoke()` now passes `options={"temperature": 0, "seed": _OLLAMA_SEED}` (`src/citesage/utils/llm_factory.py`); seed defaults to 42, override via `CITESAGE_OLLAMA_SEED`.

**Verified, not assumed:**
- Wrapper level: same prompt ×3 → 1 distinct output (was 3).
- End-to-end: `--subset 10` run twice → **every** aggregate and per-category metric identical (accuracy 0.9500 / 0.9500, citation precision 0.7000 / 0.7000, decline recall 1.0 / 1.0, fast-path ratio 0.9 / 0.9). Per-query records byte-identical once `latency_ms` (wall-clock) is excluded.
- The old code comment claiming options "breaks thinking suppression" was **empirically false**: `<think>` tags leak with *and* without options; the `</think>` strip is the actual defense. Comment corrected.
- No model-reload penalty: call latencies flat at 2.9/2.9/3.1 s.

**Residual:** baselines recorded before this commit (incl. `reports/baseline_ollama.json`, acc 64.6%) still carry the old ±6–10 pp noise floor — they are not comparable to post-pinning runs. Re-baseline before drawing any conclusion from a delta. Note the pinning makes runs *reproducible*, not *correct*: it freezes one sample of model behaviour, so absolute scores can still shift if the model or prompts change.

## 2. ~~Corpus is 1 document / 4 chunks~~ — FIXED 2026-07-17, surfaced a new finding (was CRITICAL)

**What it was:** `data/documents/` held one file; Chroma had 4 chunks. `retrieval.rerank_candidates: 15` exceeded the entire corpus, so "hybrid retrieval + RRF + reranking" was never actually exercised — every retrieval trivially returned all 4 chunks regardless of query.

**Fix shipped:** Added 15 original markdown documents (`data/documents/*.md` — RNNs, LSTM/GRU, BERT, GPT, word embeddings, optimizers, dropout/regularization, LayerNorm/BatchNorm, tokenization, positional encoding variants, ViT, RAG, fine-tuning/PEFT, quantization, diffusion models) covering adjacent ML/DL topics chosen to give real, topically-related distractors against the existing 65-question eval set. Corpus is now 16 documents / 34 chunks. `transformer_architecture.md` was left untouched.

**Verified, not assumed:**
- All 4 chunk IDs referenced by `tests/eval/golden_dataset.json` still resolve in Chroma post-ingest (content-addressed IDs, unaffected by adding unrelated files).
- Spot queries confirm topical discrimination: "How does dropout work?" → `regularization_dropout.md` top-ranked (score 4.03); "What is the self-attention formula?" → `transformer_architecture.md` (0.99); a query below the fast-path confidence bar still correctly ranked the right document first among real competitors, rather than failing.
- 149 unit/integration tests unaffected (isolated fixtures).

**New finding surfaced by this fix (not a regression — this is the corpus finally being large enough to reveal it):** across the 55 answerable golden questions, the expected source chunk reaches the reranker's candidate pool (top-15, post RRF fusion) only **80%** of the time (44/55), and survives into the final top-5 handed to generation only **58%** of the time (32/55). With the old 4-chunk corpus this was ~100% by construction, which is exactly why the old baseline's citation/accuracy numbers couldn't be trusted as retrieval quality signal.

**Follow-up — RESOLVED 2026-07-20, see gap #13.** The tuning call below was made with an offline sweep (`scripts/retrieval_recall.py`): `rerank_candidates` 15 → 20, everything else unchanged. The sweep also showed the knobs are not the real constraint — the cross-encoder is. Original text kept for context:

`retrieval.bm25_top_k` / `vector_top_k` (20 each) and `rerank_candidates` (15) in `config.yaml` were never tuned against a real multi-document corpus — they were sized when 4 chunks was the entire corpus. Whether to raise them (more recall headroom, more reranker cost) or leave them (representative of a real deployment's retrieval budget) is a tuning call, not a bug fix — don't silently change these without re-running eval to check the effect, per the "don't retune thresholds against a noisy metric" lesson from GAPS.md #1. A full 65-query LLM eval against this new corpus has **not** been run yet; `reports/baseline_ollama.json` still reflects the old 4-chunk corpus and should not be compared against a future run on this expanded one.

## 3. ~~BM25 pickle + Chroma client reconstructed on every query~~ — FIXED 2026-07-18

**What it was:** `retrieve_node` builds `Retriever()` per query → new `chromadb.PersistentClient` + full BM25 pickle deserialize from disk, every single query. Same anti-pattern that caused the model-reload OOM (`83bee9f`).

**Fix shipped:** Cached at the storage layer (`src/citesage/ingestion/storage.py`), NOT by caching the `Retriever` object — integration tests patch `nodes.Retriever` at ~10 sites and rely on per-call construction, so a cached Retriever would freeze mocks. Instead: `_get_chroma_client(path)` (`lru_cache`) and an mtime-tagged `_BM25_CACHE` — `BM25Index.load()` stats the file and reuses the cached instance only when mtime matches, so a re-ingest from *another process* (CLI ingest while the API serves) is picked up automatically; in-process `save()` refreshes the entry. The empty/missing-file case is never cached.

**Verified:** warm `Retriever()` construction 6.8 s → **~2 ms**; coherence script covers load-after-save freshness, external-rewrite detection (mtime bump → reload), and missing-file behavior; 175 tests pass. (One test-script false alarm worth remembering: a 2-doc BM25 corpus gives IDF = ln(1) = 0 for a term in 1 of 2 docs — all scores zero. Use ≥3 docs when sanity-checking BM25.)

## 4. `max_tokens` silently ignored on Ollama

**What:** `OllamaLLM.__init__` stores `num_predict` but `invoke()` never passes it (`src/citesage/utils/llm_factory.py:88-105`). The citation judge requests `max_tokens=16`, the grader 512 — Ollama ignores both and can generate unbounded output.
**Why it matters:** Latency (a chatty judge inflates p95) and silent API-contract violation; on Anthropic the same argument works, so behavior diverges by provider.
**Correction (2026-06-15):** the original advice here — "bundle with gap #1, pass `num_predict` in the options dict" — is **wrong and must not be followed**. While fixing #1 it turned out qwen3 models emit reasoning *before* their answer, so honouring `max_tokens=16` from the citation judge would truncate mid-reasoning and destroy the YES/NO/PARTIAL verdict. `max_tokens` being ignored is what currently keeps the judge working.
**Fix (scoped):** Do NOT pass `num_predict`. Instead make the contract honest: drop the unused `num_predict` parameter from `OllamaLLM.__init__`, and document in the class docstring that token caps are not honoured on Ollama because thinking models need headroom. If a cap is ever genuinely needed, size it well above the reasoning budget (hundreds, not 16) and re-verify the judge still returns a verdict.

## 5. ~~No CI at all~~ — FIXED 2026-07-18

**Fix shipped:** `.github/workflows/test.yml` — ubuntu, uv (cached), ruff + black check, then `pytest tests/unit tests/integration` (175 tests; LLM calls stubbed). HuggingFace model cache keyed on config.yaml. The eval job is deliberately excluded (needs a live Ollama daemon or funded Anthropic credits — noted in the workflow). First green run on GitHub not yet observed — check the Actions tab after the next push; the lockfile was resolved on Windows, so a Linux-only dependency hiccup on first run is the most likely failure mode.

## 6. ~~Four copies of LLM retry logic; two copies of `_format_sources` and `_merge_usage`~~ — FIXED 2026-09-19

**What it was:** exponential-backoff retry was hand-rolled in every place that called an LLM, and the copies had drifted: different usage extraction, different logging (the eval grader's copy logged nothing at all), and different retry scope. `_merge_usage` existed twice. By the time this was fixed there were **three** retry copies, not four — the `generator.py` copy (and with it the duplicate `_format_sources`) went away with the dead-code deletion in #7.

**Fix shipped:** new `src/citesage/utils/llm_calls.py` holds the single implementation — `invoke_with_retry` (max 3 attempts, 1 s then 2 s, re-raises the last error), `extract_usage`, and `merge_usage`. Graph nodes, the citation judge, and the eval grader all call it. Retry *mechanics* are shared; failure *policy* stays with each caller, because the three genuinely differ: nodes and the eval grader let the final error propagate, while the citation judge catches it and returns a conservative `("PARTIAL", {})`. Each caller passes its own `log_event`, so retries stay distinguishable in logs. After this change every LLM `.invoke` in `src/` goes through the one helper (`pipeline.py`'s `_app.invoke` is the LangGraph app, not an LLM).

**Non-obvious constraints, recorded so nobody undoes them:**
- `nodes.py` imports the helper **under its old name**, `_llm_invoke_with_retry`. Nine integration tests patch `citesage.graph.nodes._llm_invoke_with_retry`, which only intercepts calls while that name is looked up in the `nodes` module. A direct import would silently leave those mocks intercepting nothing. A test pins the alias.
- Usage extraction had three variants. They agree on every response shape this codebase produces (verified against the real `_OllamaResponse` and LangChain `AIMessage`) and diverged only on shapes that never occur. The unified `extract_usage` never raises on any shape, including bare test doubles.
- The old citation-judge loop parsed the reply *inside* its try block, so non-text content raised, burned two more LLM calls on a deterministic failure, then returned `PARTIAL`. It now reaches the same `("PARTIAL", {})` after one call.

**Behaviour changes (all deliberate, none on a path the current providers exercise):** the eval grader now logs `eval.grader.retry` on each retry where it was previously silent; it also gains the `response_metadata["usage"]` fallback it lacked, so it can no longer under-count cost if a provider reports usage only there; and non-text judge replies stop costing two wasted retries.

**Verified:** 215 tests pass (29 new in `tests/unit/test_llm_calls.py`); ruff, black and mypy pre-commit hooks pass. The new tests were mutation-checked: six deliberate breaks (sleeping after the final attempt, retrying `BaseException` and so swallowing Ctrl-C, returning the model's own usage dict, dropping the usage fallback, removing the judge's non-text guard, raising instead of returning `PARTIAL`) were each caught. mypy: zero new errors, and **two pre-existing errors are now gone — both were mypy flagging exactly the non-text-content hazard above** (`.strip()` on `str | list` in the judge, and the old nodes helper declaring `-> tuple[str, dict]` while returning list content).

## 7. ~~Dead code: `generation/generator.py` and `prompts/v1/verify_citations.yaml`~~ — FIXED 2026-08-31

**What it was:** the `Generator` class was imported nowhere; the LangGraph nodes superseded it. `verify_citations.yaml` (plural) was never loaded — only `verify_citation.yaml` (singular) is. A newcomer (or a smaller model) would "fix" or extend the dead path and wonder why nothing changed.

**Fix shipped:** deleted both files (173 + 8 lines) and dropped the `Generator` / `GenerationResult` re-exports from `generation/__init__.py`, which now exports only `CitationVerifier` and `VerificationResult`.

**Verified, not assumed:**
- Grep across `*.py` / `*.yaml` / `*.toml` / `*.md` found the symbols only in that re-export and in prose; no live code and no test referenced them.
- `load_prompt()` resolves prompts by explicit name (no directory scan), so removing an unused YAML cannot affect loading.
- The re-export was genuinely load-bearing to delete *together with* the module: tests import `citesage.generation.citation_verifier` directly, which still executes the package `__init__`.
- 186 tests pass; ruff, black, and mypy clean on the touched files.

## 8. Untested critical paths

**What:** No unit tests for: `retrieval/reranker.py` (threshold/skip_threshold behavior), `retrieval/retriever.py` (where-filtering, `_matches_where`), `utils/llm_factory.py` (provider dispatch, Ollama error mapping, `</think>` stripping), `evaluation/run_eval.py:compute_metrics`. Existing tests cover chunker, RRF, citation verifier, config, cost tracker, and stubbed graph routing/API.
**Partially fixed 2026-07-18:** `tests/unit/test_eval_metrics.py` (26 table-driven cases) now covers `check_citations` (incl. a regression test for the historic boolean-precision bug), `_parse_grade_response`, and `_parse_grade_indices` (incl. the `'["1"]'`-parses-to-`[]` sharp edge, documented as current behavior with guidance not to delete it).
**Remaining (scoped):** `test_llm_factory.py` with a fake ollama client (provider dispatch, `OllamaConnectionError` mapping, `</think>` strip), and cases for `compute_metrics` aggregation.

## 9. Security (all LOW severity in the local-dev context, flag before any real deployment)

**Three of the four were fixed 2026-08-31; the fourth is a deliberate no-op (see below).**

- ~~**Non-constant-time API key compare**~~ — FIXED. `require_api_key` now uses `secrets.compare_digest`, comparing **UTF-8-encoded bytes** rather than `str`: `compare_digest` raises `TypeError` on a non-ASCII `str`, so a unicode key in `CITESAGE_API_KEY` would otherwise have turned a 401 into a 500. Verified: missing / wrong / near-miss (last byte differs) keys all 401, correct key 200, non-ASCII env key returns a clean 401 against an ASCII header, and dev-open mode still bypasses.
- ~~**BM25 index is `pickle.load`ed**~~ — DOCUMENTED, not structurally fixed. `BM25Index.load` now carries a `Security:` docstring section stating that unpickling executes arbitrary code, that the file must never be read from a shared/world-writable/user-uploaded location, and that it should be rebuilt from source documents rather than accepted from an untrusted party. The real fix (version-tagged JSON) is still open and still tracked here.
- ~~**Rate-limit key embeds the first 12 chars of the API key**~~ — FIXED. `_rate_limit_key` now returns `sha256(header)[:12]`, so no key material reaches limiter storage or any log line echoing the bucket. Verified the bucket is a deterministic sha256 prefix containing no substring of the key.
- **`/health` reveals whether `ANTHROPIC_API_KEY` is set** — STILL OPEN, and deliberately untouched. Dropping the `has_credentials` field would be cosmetic: the sibling `ok` field is computed from the same boolean, and `status` flips to `degraded` when credentials are absent, so the bit leaks three ways. Genuinely closing it means either authenticating `/health` or making it less informative — a product decision, not a one-liner. Do not "fix" this by deleting the field alone.
- `.env` handling is **correct** (gitignored, only `.env.example` tracked) — no action.

## 10. ~~Docs/config disagree with code~~ — FIXED 2026-09-06

**What it was:** six places where a reader would take away a wrong number or a wrong impression. All corrected in one sync pass.

- ~~`CitationVerifier.WEAK_THRESHOLD = 0.55` but docstrings say **0.3**~~ — FIXED in `citation_verifier.py` and `nodes.py:verify_citations_node`, both of which now name the constant rather than restating a literal, with a note that these have drifted before. (Audit nuance: the *module* docstring was never wrong — it referenced `WEAK_THRESHOLD` symbolically. Only two sites carried the stale 0.3.)
- ~~`graph/CLAUDE.md` says routing threshold **0.7**; `config.yaml` has **0.8**~~ — FIXED: now states 0.8 / -2.5 and points at config.yaml as the source of truth.
- ~~`RetrievalConfig.decline_threshold` code default **-5.0** vs yaml **-2.5**~~ — FIXED by **removing the default**, not by syncing it: a duplicated value can drift again, and nothing constructs `RetrievalConfig` outside `Settings(**yaml)`. A missing key now fails pydantic validation loudly instead of silently applying a threshold nobody configured. Verified both ways (loads -2.5; omitting it raises `ValidationError`).
- ~~`graph/pipeline.py` promises "fast p50 ~2 s"~~ — FIXED: p50 figures in `pipeline.py` and `graph/CLAUDE.md` are now labelled **targets for the never-run Anthropic provider**, alongside the measured Ollama reality (p50 **7.6 s**, p95 122.8 s). Note the audit's own "~6 s" was itself stale — the measured p50 is 7.6 s.
- ~~`pyproject.toml` scaffold placeholder~~ — FIXED with a real description.
- ~~Junk file `Usersadmin.claudesettings.json`~~ — DELETED (0 bytes, committed by accident in the Phase 2 commit `7ae2189`).

**Found while verifying, not in the original audit:** `tests/integration/test_graph_routing.py:558` still described the decline threshold as `-5.0`; corrected to `-2.5`. Stale counts of "149 tests" in `CLAUDE.md`/`PROJECT.md` were corrected to 186, and CLAUDE.md's "Current state" block still carried the pre-corpus-expansion baseline (acc 64.6% / cit-prec 36.9%) — refreshed to the 2026-07-20 numbers.

**Behaviour change, small but real:** `decline_threshold` is now a required config key. That is intentional, but it is not free: two config fixtures in `tests/unit/test_config.py` (the shared `_write_minimal_config` and a second inline dict in `test_per_type_override`) omitted the key and relied on the old default, so both had to gain it. Worth noting how that was missed: grepping for `RetrievalConfig(` showed no direct constructions, but configs are actually built as dicts through `Settings(**data)`, which that grep never covered. The tests caught it; the grep would not have.

## 11. Half-finished / aspirational features

- **README roadmap items** (SSE streaming via `astream_events`, weekly eval cron, feedback loop, multi-tenant): unstarted. `sse-starlette` is installed but unused — remove the dep or ship streaming.
- **RAGAS** integration exists behind `--ragas` but is unexercised (needs an eval-capable LLM; never run since Ollama switch).
- **`--rebuild` BM25 flag** documented in ingestion CLAUDE.md; `IngestPipeline.rebuild_bm25` exists but no CLI flag wires to it (`cli.py` has no `--rebuild`).
- **VCR/pytest-recording** is a dev dependency and `.gitignore` reserves `tests/fixtures/cassettes/`, but no cassette tests exist.
**Fix (scoped):** Pick per item: wire `--rebuild` into `cli.py` (10 lines), drop `sse-starlette` until streaming lands.

## 12. ~~Eval budget cap is a no-op on Ollama~~ — FIXED 2026-07-23

**Fix shipped:**
- `--estimate-cost [REPORT]` on `run_eval` projects a funded run from a prior report's measured token usage against `config.yaml` pricing, then exits without touching the pipeline. Exit code 0 = fits the budget, 1 = over, so it works as a pre-flight gate.
- Loud `*** PARTIAL RUN - n/N QUERIES COMPLETED ***` banner in `print_summary` whenever `items_completed < total_queries`, stating that the metrics cover the completed subset only and must not be committed as a baseline. ASCII-only so it survives a Windows cp1252 console.
- `tests/unit/test_budget_guard.py` (11 cases) pins both, including the off-by-one (64/65 still warns), the ASCII constraint, and the projection arithmetic. Pricing is stubbed so the budget assertions don't silently skip themselves when the configured provider is free.

**The number Phase 4 existed to produce:** measured from `reports/baseline_ollama.json` (78,452 in / 85,999 out over 65 queries = 1,207 in / 1,323 out per query), a full 65-query Anthropic run projects to **$1.53 upper bound** (all tokens at Sonnet $3/$15 per M) against the **$2.00** cap — it fits, with ~31% headroom. Lower bound at Haiku rates is $0.13; true cost sits between, since generation runs on Sonnet and grading on Haiku.

**Read the headroom carefully before spending:** the upper bound is *not* conservative in every direction. It scales Ollama-measured tokens, and qwen3's output count is inflated by `<think>` reasoning blocks Claude won't emit — that pushes the real bill *down*. But nothing in the projection covers retries (3 attempts per call on failure), RAGAS if `--ragas` is passed, or a prompt change between now and the run — all of which push *up*. $1.53 of a $2.00 cap is not much room for a surprise. Pass `--budget` explicitly and re-run `--estimate-cost` immediately before the funded run rather than trusting this figure.

**Verified:** `--estimate-cost` run against both the live Ollama config (correctly projects $0.00, free models) and a temporarily-swapped Anthropic config (the $1.53 above; config.yaml restored, `git diff` clean afterwards).

**Original finding, for context:**

**What:** `BUDGET_CAP_USD = 2.0` stops the run when cumulative cost hits the cap — but Ollama pricing is configured as $0, so the cap never triggers locally. Harmless today; on Anthropic the cap will stop a full 65-query run mid-flight if Sonnet pricing makes a run cost >$2 (plausible: ~2.7k tokens/query avg).
**Why it matters:** The first funded Anthropic run may silently stop early and produce a partial report that reads like a full one (`items_completed` < `total_queries` is recorded, but the summary doesn't shout).
**Fix (scoped):** Before the Anthropic run: estimate cost (65 × avg tokens × Sonnet pricing), pass `--budget` explicitly, and add a loud `*** PARTIAL RUN ***` banner to `print_summary` when `items_completed < total_queries`. ~10 lines.

## 13. The cross-encoder reranker is the retrieval ceiling — and its scores don't separate answerable from unanswerable (NEW 2026-07-20, HIGH)

**What:** Measured offline with `scripts/retrieval_recall.py` over the 55 answerable golden questions (no LLM calls; BM25/vector rankings and cross-encoder scores precomputed per question, so configs are compared by re-slicing).

Retrieval reaches the right chunk; the reranker then throws it away. With `rerank_candidates: 20`, the expected chunk is in the candidate pool **84%** of the time but survives into the final top-5 only **60%** of the time. Where `ms-marco-MiniLM-L-6-v2` ranks the correct chunk across the whole 34-chunk corpus:

| CE rank of correct chunk | share |
|---|---|
| 1 | 29% |
| 2–5 | 29% (→ 58% reach top-5) |
| 6–15 | 18% |
| **16+ (below half the corpus)** | **24%** |

Final top-5 recall equals the reranker's own top-5 rate almost exactly — fusion and pool size are not the binding constraint. Miss classification at the tuned config: **13 rerank-drop, 8 both-miss, 1 rrf-dilution.**

**Why the config knobs can't fix it:** the sweep raised pool recall to 87% (candidates 30, bm25/vector 30) and final recall still sat at 60% — the cross-encoder re-buries the chunk regardless of what it is handed. `rerank_top_k` 5 → 7 does lift final recall to 64%, but it adds two more distractor slots to the generation context, which works directly against citation precision (the metric this was meant to rescue). Not taken.

**Reranker bake-off (offline, same 55 questions, pool held at 20):**

| model | final top-5 recall | rerank 20 candidates (CPU) |
|---|---|---|
| `ms-marco-MiniLM-L-6-v2` (current) | 60% | **385 ms** |
| `ms-marco-MiniLM-L-12-v2` | 62% | — |
| `BAAI/bge-reranker-base` | 53% (worse) | — |
| `BAAI/bge-reranker-v2-m3` | **71%** | **12,860 ms** |

**Why the obvious upgrade is rejected:** `bge-reranker-v2-m3` is the only model that meaningfully beats the incumbent (+11pp), but at 12.9 s to rerank 20 candidates on CPU it is 33× slower than L-6 and **2.5× the entire 5 s p95 target on its own, before a single LLM token**. The GPU is already contended by Ollama. `L-12` buys +2pp (one question — noise at n=55) for roughly double the compute. So no swap.

**Second finding, arguably worse:** cross-encoder scores barely separate answerable from unanswerable questions, which is the root cause of decline-recall 60% — not a bad threshold value. Top-1 score distributions:

| model | answerable top-1 (p25 / med) | unanswerable top-1 (p25 / med / max) |
|---|---|---|
| ms-marco L-6 | 0.535 / 2.518 | -3.310 / **-2.797** / 2.860 |
| bge-v2-m3 | 0.841 / 0.923 | 0.220 / 0.441 / 0.933 |

Unanswerable top-1 has median **-2.797** against a `decline_threshold` of **-2.5**, so roughly half of unanswerable questions score above the gate and are never auto-declined. This is *not* threshold-tunable: answerable p25 (0.535) sits below unanswerable max (2.860), so any gate strict enough to catch the leakers false-declines a large slice of answerable questions — exactly the -3.0 → -2.5 oscillation already recorded in `config.yaml`. Both models leak 1/10 unanswerable above the answerable median, so **bge buys recall, not discrimination**.

**Confirmed end-to-end 2026-07-20 (this is the useful part).** A full deterministic 65/65 Ollama eval with `rerank_candidates: 20` reproduced the previous baseline almost exactly — accuracy **70.0% → 70.0%**, decline recall **60.0% → 60.0%**, citation precision **25.07% → 25.17%**, and *every* per-category accuracy identical to three decimals (ambiguous 0.333, exact_term 0.722, factual_lookup 0.849, multi_hop 0.429, unanswerable 0.600). p95 122.8 s vs 123.7 s, fast-path ratio unchanged at 0.646.

That null is the evidence, not a disappointment: pool recall rose 78% → 84% and **nothing downstream moved at all**, because the extra chunks entering the candidate pool are re-buried by the cross-encoder before they ever reach generation. Retrieval breadth is not the constraint — the reranker is. Any future work that tunes `bm25_top_k` / `vector_top_k` / `rerank_candidates` and reports a metric change should be treated as suspect until the reranker itself changes.

**Fix (scoped, none of it cheap — this is a "know the ceiling" entry, not a quick win):**
- Accept ~60% final recall as the local-CPU ceiling and stop tuning retrieval knobs against it.
- If a GPU is ever free: re-time `bge-reranker-v2-m3` on CUDA; +11pp recall is worth real money if it fits the latency budget there.
- Decline routing needs a signal that isn't the cross-encoder score (the LLM grader already exists for this) — treat `decline_threshold` as a coarse pre-filter, not the decision.
- Do not read a citation-precision change after this commit as a retrieval win: `rerank_candidates` 15 → 20 changes the *pool*, not what generation sees.

## 14. ~~Chunk IDs depended on the OS path separator~~ (FIXED 2026-12-03)

**What:** `_make_chunk_id` hashed `chunk_text + source_file`, and `source_file` is `str(path)`, so the same file got `data\documents\x.md` on Windows and `data/documents/x.md` on macOS/Linux. Rebuilding the index on the Mac gave 34/34 identical chunk texts and 0/34 identical IDs. The golden set's `expected_source_chunks` were built on Windows, so after any rebuild on another OS every expected ID would have stopped resolving and citation precision would have read 0% with no error.

**Fix shipped:** `_make_chunk_id` normalises `\` to `/` before hashing (stored `source_file` metadata unchanged). Index rebuilt on macOS; the 56 golden references (4 distinct chunks) were remapped by identical content, and all 34 old-to-new pairs are saved in `docs/eval/chunk_id_map_2026-12-03.json` so IDs in reports written before this date stay translatable. Verified: Chroma and BM25 hold the same 34 new IDs, every golden reference resolves, and `scripts/retrieval_recall.py` reproduces #13 exactly (pool 84%, final top-5 60%, misses 13 rerank-drop / 8 both-miss / 1 rrf-dilution).

**Still true:** IDs depend on the path as passed to ingest (relative vs absolute, and the API's temp-dir uploads get temp paths). Ingest the corpus from the repo root with `data/documents/`.
