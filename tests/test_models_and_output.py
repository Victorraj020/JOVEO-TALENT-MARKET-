"""Tests for Pydantic validation, structured output retry, and Markdown/JSON rendering."""

from __future__ import annotations

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, ValidationError
import pytest

from scout.llm import invoke_structured_with_retry
from scout.models import HiringOutlook, IntakeEvaluation


class _FakeStructuredRunnable:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    def invoke(self, messages):
        resp = self._responses[self.calls]
        self.calls += 1
        if isinstance(resp, Exception):
            raise resp
        return resp


class _FakeLLM:
    def __init__(self, responses):
        self._runnable = _FakeStructuredRunnable(responses)

    def with_structured_output(self, schema_cls):
        return self._runnable


def test_structured_output_retries_on_validation_error_and_recovers():
    bad_dict = {"is_clear": "not_a_bool_list", "clarification_questions": [1, 2, 3, 4]}
    good = IntakeEvaluation(is_clear=True, ambiguity_reasons=[], clarification_questions=[])
    fake_llm = _FakeLLM([ValueError("malformed"), good])

    result = invoke_structured_with_retry(
        fake_llm,  # type: ignore[arg-type]
        IntakeEvaluation,
        [HumanMessage(content="test")],
        max_retries=2,
    )
    assert result.is_clear is True
    assert fake_llm._runnable.calls == 2


def test_hiring_outlook_rejects_invalid_rating():
    with pytest.raises(ValidationError):
        HiringOutlook(rating="Impossible", reason="Invalid rating")  # type: ignore[arg-type]

