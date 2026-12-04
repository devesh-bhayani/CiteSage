# CiteSage — Document QA with Verified Citations

Architecture & design context: **PROJECT.md** (what this is, how the pipeline flows, what's load-bearing).
Known issues & scoped fixes: **GAPS.md** (audit ordered by severity — check it before "discovering" a problem).

## Tech Stack
- Python 3.11+, uv, LangGraph, ChromaDB, rank_bm25, sentence-transformers
- all-MiniLM-L6-v2 (embeddings), cross-encoder/ms-marco-MiniLM-L-6-v2 (reranker)
- FastAPI, Streamlit, RAGAS, pytest + pytest-vcr

## Key Commands
- Lint: `ruff check src/ --fix && black --target-version py311 src/`
- Test: `pytest tests/ -q` (215 tests = 175 unit + 40 integration; ~4–8 s once model caches are warm)
- Eval (full, 40–90 min on Ollama): `python -m citesage.evaluation.run_eval --dataset tests/eval/golden_dataset.json --output reports/baseline_ollama.json --errors reports/baseline_ollama_errors.jsonl`
- Eval smoke (cheap, do this first): add `--subset 5` or `--category factual_lookup`
- Cost pre-flight (free, no queries run): `--estimate-cost` — projects spend vs `--budget` from a prior report's tokens; exit 1 = over budget
- Regression diff: `python -m citesage.evaluation.check_regression --baseline <old> --current <new>`
- Ingest: `python -m citesage.cli --ingest data/documents/`
- Query: `python -m citesage.cli "question"`
- Serve: `uvicorn citesage.api.main:app --reload`
- UI: `streamlit run src/citesage/ui/app.py`
- Use the venv python on this machine (macOS/Apple Silicon): `.venv/bin/python`
- Env setup from scratch: `uv sync` — creates `.venv` on Python 3.11 from the committed `uv.lock`.
  Do NOT use `uv sync --extra dev`: it errors, because dev deps live in `[dependency-groups]`, not `optional-dependencies`.

## Critical Rules
- YOU MUST cite-or-decline: never generate answers unsupported by retrieved context.
- YOU MUST use token-based chunking via tiktoken length_function, NOT character count.
- YOU MUST retry all LLM calls with exponential backoff (max 3, base 1s) — via `utils/llm_calls.invoke_with_retry`, the single implementation. Never hand-roll a retry loop; catch around the call if you need a fallback value instead of an exception.
- NEVER hardcode model names — use config.yaml. NEVER write inline prompt strings — YAML in `src/citesage/prompts/v1/`.
- Use the grader model (Haiku-class) for routing/grading/judging; generator model (Sonnet-class) for generation only.
- All components (chunker, retriever, embedder, reranker) must be swappable via config. Log token usage per query.
- Type hints on all functions. Google-style docstrings on public functions. Black, ruff, mypy (enforced by pre-commit — a failing hook blocks the commit).

## Conventions
- Per-package `CLAUDE.md` files in `src/citesage/*/` carry module-specific rules — read the one for the package you're editing. (Warning: some contain stale numbers; config.yaml is the source of truth for thresholds.)
- Structured logging only: `structlog.get_logger(__name__)`, event names namespaced like `graph.retrieve`, `pipeline.complete`.
- Config: pydantic models in `src/citesage/config/__init__.py`; `get_settings()` is lru_cached — restart the process (or `get_settings.cache_clear()`) after editing config.yaml.
- Errors from the API follow RFC 7807; loaders raise `ValueError` for user-input problems.
- Dataclasses for result types (`PipelineResult`, `VerificationResult`, `QueryCost`).

## Gotchas (things that WILL bite you)
- **Eval exit code 1 = targets missed, not a crash.** Read the printed summary before diagnosing a "failure".
- **Eval writes output files only at the very end.** A killed run leaves stale files; check the JSON `timestamp` field before trusting `reports/baseline_ollama.json`.
- **Ollama decoding is pinned** (`temperature: 0` + `CITESAGE_OLLAMA_SEED`, default 42) in `utils/llm_factory.py`, so repeat runs are reproducible. Historic baselines taken before this pinning carry a ±6–10 pp noise floor — don't compare across that boundary.
- **`options` on `ollama.chat()` is safe — but never add `num_predict` to it.** The citation judge asks for `max_tokens=16` and qwen3 models emit reasoning *before* the verdict, so a low token cap truncates mid-reasoning and destroys the YES/NO/PARTIAL answer. `max_tokens` being a no-op on Ollama is load-bearing, not a bug to fix (GAPS.md #4).
- **`think=False` does not actually suppress reasoning** on qwen3 models — tags leak with and without `options`. The `content.split("</think>")[-1]` strip in `OllamaLLM.invoke` is the real defense. Don't delete it.
- **The `lru_cache` model loaders** (`_load_cross_encoder` in `retrieval/reranker.py`, `_load_embedder` in `ingestion/storage.py`) **prevent an OOM** that used to kill eval runs at ~query 20. Never remove them.
- **Changing chunk size/overlap or chunking logic silently invalidates all `expected_source_chunks` IDs** in `tests/eval/golden_dataset.json` (IDs are SHA-256 of content+path; path separators are normalised to `/`, GAPS.md #14). Ingest from the repo root with `data/documents/`: an absolute path gives different IDs. Pre-2026-12-03 report IDs translate via `docs/eval/chunk_id_map_2026-12-03.json`.
- `generation/` holds only the citation verifier. The dead `generator.py` and the unused plural `prompts/v1/verify_citations.yaml` were deleted (GAPS.md #7); the live prompt is `verify_citation.yaml` (singular). Don't reintroduce them — the graph nodes are the generation path.
- config.yaml is found by walking up from cwd; tests chdir to repo root via `tests/conftest.py`.
- First query per process is slow (~30–60 s model cold-load). Ollama timeout is 180 s (`CITESAGE_OLLAMA_TIMEOUT`) to survive generator↔grader model swaps.
- **Line endings are normalized to LF by `.gitattributes` (`* text=auto`).** If a checkout ever again shows dozens of files as wholly modified, that is CRLF drift from a Windows checkout, NOT real edits — confirm with `git diff --ignore-all-space --stat` (empty = line endings only) before changing anything. Note `git status` can also show stale entries after a bulk rewrite; `git add --renormalize .` clears the stat cache.
- **`pre-commit` hooks embed an absolute interpreter path** in `.git/hooks/pre-commit`, so they break when the repo moves machines. Re-run `pre-commit install` after a move.
- **`pytest-timeout` is NOT a dev dependency** — `--timeout` is not a valid pytest flag in this repo.
- **A fresh machine downloads models on first test run** (tiktoken `cl100k_base`, `all-MiniLM-L6-v2`, `ms-marco-MiniLM-L-6-v2`). Pre-warm them; a sleeping laptop or flaky link stalls *collection* for hours and surfaces as `ChunkedEncodingError` in `test_chunker.py`, which looks like a test failure but is a download failure.
- When timing or exit-checking a run, don't pipe pytest into `tail` — you capture the pipe's exit code, not pytest's (and zsh uses `$pipestatus`, not `$PIPESTATUS`).
- Windows: use here-strings/heredocs for multi-line commit messages.

## Current state (2026-09-06)
- Provider is `ollama` in config.yaml. The Anthropic "green run" (the only path to the Phase-3 targets, esp. p95 < 5 s) has never run — blocked on API credits. `--estimate-cost` projects it at $1.53 against the $2.00 cap (GAPS.md #12); re-run it immediately before spending, the headroom is thin.
- Latest committed baseline (`reports/baseline_ollama.json`, 2026-07-20, 65/65 on the 16-doc corpus): all 4 Phase-3 targets FAIL — accuracy **70.0%** (target ≥85%), citation precision **25.2%** (≥90%), decline recall **60.0%** (≥85%), p50 **7.6 s** / p95 **122.8 s** (<5 s). Don't quote these as achievements.
- The binding constraint is the **cross-encoder reranker**, not retrieval breadth (GAPS.md #13): raising `rerank_candidates` 15→20 lifted candidate-pool recall 78%→84% and moved nothing downstream. Treat any metric change attributed to `bm25_top_k` / `vector_top_k` / `rerank_candidates` as suspect until the reranker itself changes.

## Compaction
Preserve: modified file list, current phase, active test failures, arch decisions.
