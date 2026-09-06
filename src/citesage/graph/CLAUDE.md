# LangGraph Rules
FAST PATH: retrieve → rerank → generate → END (3 nodes)
THOROUGH PATH: retrieve → rerank → grade → generate → verify → END (6 nodes, conditional rewrite loop)
Route by reranker score, not LLM call. `confidence_threshold` is **0.8** and `decline_threshold` **-2.5** — config.yaml is the source of truth, not this file.
State: question, retrieved_chunks, reranked_chunks, reranker_top_score, answer, citations, confidence, path_taken, retry_count, error.
Guard rails: max 1 rewrite, max 1 regeneration. After max: confidence="low", not silent failure.
Latency: fast p50 ~2s / thorough p50 ~5s are **targets for the Anthropic provider, which has never been run**. Measured on Ollama: p50 7.6s, p95 122.8s (reports/baseline_ollama.json, 2026-07-20). Never quote the targets as achieved.
