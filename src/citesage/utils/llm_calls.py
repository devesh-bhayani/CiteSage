"""Shared helpers for calling LLMs: retry with backoff, and token-usage accounting.

Every LLM call in CiteSage goes through :func:`invoke_with_retry`, the single
implementation of the project rule "retry all LLM calls with exponential
backoff (max 3, base 1s)". It replaces three hand-rolled loops (graph nodes,
citation verifier, eval grader) that had already drifted apart in logging and
usage extraction — see GAPS.md #6.

Retry mechanics live here; failure *policy* stays with each caller. The graph
nodes and the eval grader let the final exception propagate, while the
citation verifier catches it and returns a conservative ``"PARTIAL"`` verdict.
"""

from __future__ import annotations

import time
from typing import Any, Protocol

import structlog

logger = structlog.get_logger(__name__)

DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BASE_DELAY_S = 1.0


class SupportsInvoke(Protocol):
    """Anything with a LangChain-style ``invoke(messages)`` method.

    Covers both LangChain chat models and the duck-typed ``OllamaLLM`` wrapper,
    which is deliberately not a ``BaseChatModel``.
    """

    def invoke(self, messages: list[Any], /) -> Any: ...


def extract_usage(response: Any) -> dict:
    """Return the token-usage dict from an LLM response, or ``{}``.

    Reads ``usage_metadata`` (populated by LangChain's ``AIMessage`` and by the
    Ollama wrapper), falling back to ``response_metadata["usage"]``. Never
    raises: a missing or non-dict value at either location counts as absent,
    so unusual response shapes and test doubles degrade to ``{}``.

    Args:
        response: The object returned by ``llm.invoke``.

    Returns:
        A new dict of token counts; empty when the response reports none.
    """
    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict) and usage:
        return dict(usage)
    metadata = getattr(response, "response_metadata", None)
    if isinstance(metadata, dict):
        fallback = metadata.get("usage")
        if isinstance(fallback, dict):
            return dict(fallback)
    return {}


def invoke_with_retry(
    llm: SupportsInvoke,
    messages: list[Any],
    *,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    base_delay: float = DEFAULT_BASE_DELAY_S,
    log_event: str = "llm.retry",
) -> tuple[Any, dict]:
    """Invoke *llm* on *messages*, retrying failures with exponential backoff.

    Sleeps ``base_delay * 2 ** (attempt - 1)`` seconds between attempts (1 s
    then 2 s with the defaults), never after the final one. Any ``Exception``
    is retried. Once every attempt has failed, the last exception is re-raised;
    callers that want a fallback value instead should catch around this call.

    Args:
        llm: The model to call.
        messages: The messages to send.
        max_attempts: Total attempts, including the first. Must be >= 1.
        base_delay: Seconds to wait after the first failure.
        log_event: structlog event name for the per-retry warning, so each
            caller's retries stay distinguishable in the logs.

    Returns:
        ``(content, usage)``: the response's ``content`` exactly as the model
        returned it (a ``str`` for every provider CiteSage configures), and its
        token usage from :func:`extract_usage`.

    Raises:
        ValueError: If ``max_attempts`` is less than 1.
        Exception: Whatever the final attempt raised, if every attempt failed.
    """
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")

    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = llm.invoke(messages)
        except Exception as exc:
            last_exc = exc
            if attempt < max_attempts:
                delay = base_delay * (2 ** (attempt - 1))
                logger.warning(log_event, attempt=attempt, delay=delay, error=str(exc))
                time.sleep(delay)
            continue
        return response.content, extract_usage(response)

    assert last_exc is not None  # max_attempts >= 1 and every attempt failed
    raise last_exc


def merge_usage(base: dict, new: dict) -> dict:
    """Accumulate flat token counts across LLM calls.

    Numeric values are summed per key; for non-numeric values the first one
    seen is kept. Neither argument is mutated.

    Args:
        base: Usage accumulated so far.
        new: Usage from the latest call.

    Returns:
        A new dict holding the merged counts.
    """
    merged = dict(base)
    for key, value in new.items():
        if isinstance(value, (int, float)):
            merged[key] = merged.get(key, 0) + value
        else:
            merged.setdefault(key, value)
    return merged
