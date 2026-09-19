"""Unit tests for the shared LLM-call helpers (GAPS.md #6).

``utils/llm_calls.py`` is the single implementation of the project rule
"retry all LLM calls with exponential backoff (max 3, base 1s)". It replaced
three hand-rolled loops that had drifted apart, so these tests pin both the
shared mechanics and each caller's deliberately different failure policy:

- graph nodes    -> the final error propagates
- eval grader    -> the final error propagates (a grading failure stops the run)
- citation judge -> never raises; returns a conservative ("PARTIAL", {})

``time.sleep`` is patched throughout, so no test waits on a real backoff.
"""

from __future__ import annotations

from unittest.mock import MagicMock, call, patch

import pytest
from langchain_core.messages import AIMessage

from citesage.utils import llm_calls
from citesage.utils.llm_calls import (
    DEFAULT_BASE_DELAY_S,
    DEFAULT_MAX_ATTEMPTS,
    extract_usage,
    invoke_with_retry,
    merge_usage,
)
from citesage.utils.llm_factory import _OllamaResponse

_SLEEP = "citesage.utils.llm_calls.time.sleep"
_MESSAGES = ["msg"]


def _response(content: str = "ok", usage: dict | None = None) -> MagicMock:
    resp = MagicMock()
    resp.content = content
    resp.usage_metadata = usage if usage is not None else {}
    resp.response_metadata = {}
    return resp


# ---------------------------------------------------------------------------
# invoke_with_retry — the retry mechanics
# ---------------------------------------------------------------------------


class TestInvokeWithRetry:
    def test_defaults_honour_the_project_retry_rule(self):
        """CLAUDE.md: max 3 attempts, base delay 1 s."""
        assert DEFAULT_MAX_ATTEMPTS == 3
        assert DEFAULT_BASE_DELAY_S == 1.0

    def test_first_attempt_success_returns_content_and_usage(self):
        llm = MagicMock()
        llm.invoke.return_value = _response("hello", {"input_tokens": 4})
        with patch(_SLEEP) as sleep:
            content, usage = invoke_with_retry(llm, _MESSAGES)
        assert content == "hello"
        assert usage == {"input_tokens": 4}
        llm.invoke.assert_called_once_with(_MESSAGES)
        sleep.assert_not_called()

    def test_recovers_after_transient_failures(self):
        llm = MagicMock()
        llm.invoke.side_effect = [RuntimeError("a"), RuntimeError("b"), _response()]
        with patch(_SLEEP) as sleep:
            content, _ = invoke_with_retry(llm, _MESSAGES)
        assert content == "ok"
        assert llm.invoke.call_count == 3
        assert sleep.call_args_list == [call(1.0), call(2.0)]

    def test_exhausted_attempts_reraise_the_last_error(self):
        llm = MagicMock()
        llm.invoke.side_effect = [
            ValueError("first"),
            KeyError("second"),
            RuntimeError("last"),
        ]
        with patch(_SLEEP) as sleep, pytest.raises(RuntimeError, match="last"):
            invoke_with_retry(llm, _MESSAGES)
        assert llm.invoke.call_count == 3
        # Backoff happens *between* attempts only — never after the final one.
        assert sleep.call_args_list == [call(1.0), call(2.0)]

    def test_custom_attempts_and_base_delay_double_each_time(self):
        llm = MagicMock()
        llm.invoke.side_effect = RuntimeError("down")
        with patch(_SLEEP) as sleep, pytest.raises(RuntimeError):
            invoke_with_retry(llm, _MESSAGES, max_attempts=4, base_delay=0.5)
        assert llm.invoke.call_count == 4
        assert sleep.call_args_list == [call(0.5), call(1.0), call(2.0)]

    def test_single_attempt_never_sleeps(self):
        llm = MagicMock()
        llm.invoke.side_effect = RuntimeError("down")
        with patch(_SLEEP) as sleep, pytest.raises(RuntimeError):
            invoke_with_retry(llm, _MESSAGES, max_attempts=1)
        llm.invoke.assert_called_once()
        sleep.assert_not_called()

    def test_rejects_non_positive_max_attempts_without_calling(self):
        llm = MagicMock()
        with pytest.raises(ValueError, match="max_attempts"):
            invoke_with_retry(llm, _MESSAGES, max_attempts=0)
        llm.invoke.assert_not_called()

    def test_keyboard_interrupt_is_not_retried(self):
        """Only ``Exception`` is retried: Ctrl-C mid-eval must stop at once."""
        llm = MagicMock()
        llm.invoke.side_effect = KeyboardInterrupt
        with patch(_SLEEP) as sleep, pytest.raises(KeyboardInterrupt):
            invoke_with_retry(llm, _MESSAGES)
        llm.invoke.assert_called_once()
        sleep.assert_not_called()

    def test_each_retry_logs_the_callers_event_name(self):
        llm = MagicMock()
        llm.invoke.side_effect = [RuntimeError("boom"), _response()]
        with patch(_SLEEP), patch.object(llm_calls, "logger") as logger:
            invoke_with_retry(llm, _MESSAGES, log_event="custom.retry")
        logger.warning.assert_called_once_with(
            "custom.retry", attempt=1, delay=1.0, error="boom"
        )

    def test_content_is_returned_exactly_as_the_model_gave_it(self):
        """No coercion here — callers own parsing and their own edge cases."""
        llm = MagicMock()
        blocks = [{"type": "text", "text": "hi"}]
        llm.invoke.return_value = _response()
        llm.invoke.return_value.content = blocks
        content, _ = invoke_with_retry(llm, _MESSAGES)
        assert content is blocks


# ---------------------------------------------------------------------------
# extract_usage — must agree with every old copy and never raise
# ---------------------------------------------------------------------------


class TestExtractUsage:
    def test_real_ollama_response(self):
        resp = _OllamaResponse(
            content="x",
            usage_metadata={"input_tokens": 12, "output_tokens": 34},
            response_metadata={"model": "qwen3:8b"},
        )
        assert extract_usage(resp) == {"input_tokens": 12, "output_tokens": 34}

    def test_real_ollama_response_without_counts_is_empty(self):
        """The wrapper puts no ``usage`` key in response_metadata."""
        resp = _OllamaResponse(content="x", response_metadata={"model": "qwen3:8b"})
        assert extract_usage(resp) == {}

    def test_real_langchain_ai_message(self):
        msg = AIMessage(
            content="x",
            usage_metadata={"input_tokens": 3, "output_tokens": 5, "total_tokens": 8},
        )
        assert extract_usage(msg) == {
            "input_tokens": 3,
            "output_tokens": 5,
            "total_tokens": 8,
        }

    def test_falls_back_to_response_metadata_usage(self):
        msg = AIMessage(content="x", response_metadata={"usage": {"input_tokens": 7}})
        assert extract_usage(msg) == {"input_tokens": 7}

    def test_empty_usage_metadata_also_falls_back(self):
        resp = _response(usage={})
        resp.response_metadata = {"usage": {"output_tokens": 2}}
        assert extract_usage(resp) == {"output_tokens": 2}

    def test_returns_a_copy_not_the_models_own_dict(self):
        source = {"input_tokens": 1}
        usage = extract_usage(_response(usage=source))
        usage["input_tokens"] = 999
        assert source == {"input_tokens": 1}

    @pytest.mark.parametrize(
        "response",
        [
            MagicMock(),  # auto-attributes are truthy non-dicts
            object(),  # no attributes at all
            None,
        ],
        ids=["bare-magicmock", "plain-object", "none"],
    )
    def test_unusual_shapes_degrade_to_empty_without_raising(self, response):
        assert extract_usage(response) == {}

    def test_non_dict_values_count_as_absent(self):
        resp = MagicMock()
        resp.usage_metadata = ["not", "a", "dict"]
        resp.response_metadata = {"usage": "also not a dict"}
        assert extract_usage(resp) == {}


# ---------------------------------------------------------------------------
# merge_usage
# ---------------------------------------------------------------------------


class TestMergeUsage:
    def test_sums_numeric_counts_and_adds_new_keys(self):
        merged = merge_usage(
            {"input_tokens": 10, "output_tokens": 5},
            {"input_tokens": 3, "total_tokens": 8},
        )
        assert merged == {"input_tokens": 13, "output_tokens": 5, "total_tokens": 8}

    def test_keeps_the_first_non_numeric_value(self):
        merged = merge_usage({"model": "a"}, {"model": "b"})
        assert merged == {"model": "a"}

    def test_mutates_neither_argument(self):
        base, new = {"input_tokens": 1}, {"input_tokens": 2}
        merge_usage(base, new)
        assert base == {"input_tokens": 1}
        assert new == {"input_tokens": 2}

    def test_empty_inputs(self):
        assert merge_usage({}, {}) == {}
        assert merge_usage({"input_tokens": 1}, {}) == {"input_tokens": 1}


# ---------------------------------------------------------------------------
# Caller policies — mechanics are shared, failure handling is not
# ---------------------------------------------------------------------------


class TestCallerFailurePolicy:
    def test_graph_nodes_alias_is_the_shared_helper(self):
        """Nine integration tests patch ``nodes._llm_invoke_with_retry``.

        The alias must stay a module-level name in ``nodes`` for those patches
        to intercept anything — don't "tidy" it into a direct import.
        """
        from citesage.graph import nodes

        assert nodes._llm_invoke_with_retry is invoke_with_retry

    def test_citation_judge_returns_partial_after_all_attempts_fail(self):
        from citesage.generation.citation_verifier import CitationVerifier

        llm = MagicMock()
        llm.invoke.side_effect = RuntimeError("judge down")
        with patch(
            "citesage.generation.citation_verifier.get_grader_llm", return_value=llm
        ):
            verifier = CitationVerifier()
        with patch(_SLEEP):
            verdict, usage = verifier._llm_judge({"system": "s"}, "claim", "source")
        assert (verdict, usage) == ("PARTIAL", {})
        assert llm.invoke.call_count == 3

    def test_citation_judge_non_text_reply_is_partial_without_retrying(self):
        """The old loop parsed inside its try block, so this deterministic
        failure burned two extra calls before reaching the same verdict."""
        from citesage.generation.citation_verifier import CitationVerifier

        llm = MagicMock()
        llm.invoke.return_value = _response()
        llm.invoke.return_value.content = [{"type": "text", "text": "YES"}]
        with patch(
            "citesage.generation.citation_verifier.get_grader_llm", return_value=llm
        ):
            verifier = CitationVerifier()
        with patch(_SLEEP) as sleep:
            verdict, usage = verifier._llm_judge({"system": "s"}, "claim", "source")
        assert (verdict, usage) == ("PARTIAL", {})
        llm.invoke.assert_called_once()
        sleep.assert_not_called()

    def test_eval_grader_propagates_after_all_attempts_fail(self):
        from citesage.evaluation.run_eval import AnswerGrader

        llm = MagicMock()
        llm.invoke.side_effect = RuntimeError("grader down")
        with patch("citesage.evaluation.run_eval.get_grader_llm", return_value=llm):
            grader = AnswerGrader()
        with patch(_SLEEP), pytest.raises(RuntimeError, match="grader down"):
            grader.grade("q", "expected", "actual")
        assert llm.invoke.call_count == 3

    def test_eval_grader_parses_a_successful_reply(self):
        from citesage.evaluation.run_eval import AnswerGrader

        llm = MagicMock()
        llm.invoke.return_value = _response(
            '{"verdict": "correct", "reason": "matches"}',
            {"input_tokens": 50, "output_tokens": 10},
        )
        with patch("citesage.evaluation.run_eval.get_grader_llm", return_value=llm):
            grader = AnswerGrader()
        verdict, reason, cost = grader.grade("q", "expected", "actual")
        assert (verdict, reason) == ("correct", "matches")
        assert cost >= 0.0
        llm.invoke.assert_called_once()
