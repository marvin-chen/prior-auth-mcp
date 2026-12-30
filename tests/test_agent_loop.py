"""Mocked integration tests for the MCP-connected Claude agent loop, guardrails, and CLI.

All tests mock the Anthropic API client and run with `ANTHROPIC_API_KEY` unset
(zero API key, zero spend) while exercising the real local MCP stdio server.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from io import StringIO
from typing import Any

import pytest
from anthropic.types import MessageParam, TextBlockParam, ToolParam
from rich.console import Console

from agent.client import (
    DEFAULT_MODEL,
    SUBMIT_DECISION_TOOL_NAME,
    CascadingPriorAuthAgent,
    MockMessage,
    MockToolUseBlock,
    MockUsage,
    PriorAuthAgent,
    resolve_model,
    verify_citations,
    verify_tool_trace_consistency,
)
from agent.schemas import CriterionEvidence, DecisionStatus, MissingCriterion, PriorAuthDecision
from agent.telemetry import ToolCallTrace, estimate_cost_usd
from cli import run_cli


class ScriptedMessagesAPI:
    """Deterministic mock of `AsyncAnthropic.messages` that records all outbound calls."""

    def __init__(self, responses: Sequence[MockMessage]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def create(
        self,
        *,
        max_tokens: int,
        messages: Iterable[MessageParam],
        model: str,
        system: str | Iterable[TextBlockParam],
        tools: Iterable[ToolParam],
    ) -> MockMessage:
        call_index = len(self.calls)
        self.calls.append(
            {
                "max_tokens": max_tokens,
                "messages": list(messages),
                "model": model,
                "system": list(system) if not isinstance(system, str) else system,
                "tools": list(tools),
            }
        )
        if call_index >= len(self._responses):
            return self._responses[-1]
        return self._responses[call_index]


class ScriptedAnthropicClient:
    """Wrapper matching `AnthropicClientLike` around `ScriptedMessagesAPI`."""

    def __init__(self, responses: Sequence[MockMessage]) -> None:
        self.api = ScriptedMessagesAPI(responses)

    @property
    def messages(self) -> ScriptedMessagesAPI:
        return self.api


async def test_agent_multi_turn_approval_with_prompt_caching_and_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    note = (
        "Patient Name: Jane Doe\n"
        "DOB: 02/14/1980\n"
        "Lumbar spine exam shows positive left straight-leg raise and L5 radiculopathy (M54.16).\n"
        "Completed 8 weeks of physical therapy and NSAIDs without relief."
    )

    mock_client = ScriptedAnthropicClient(
        [
            MockMessage(
                content=[
                    MockToolUseBlock(
                        id="tu_1",
                        name="get_coverage_policy",
                        input={"cpt_code": "72148"},
                    ),
                    MockToolUseBlock(
                        id="tu_2",
                        name="lookup_icd10",
                        input={"query": "M54.16"},
                    ),
                ],
                usage=MockUsage(
                    input_tokens=400,
                    output_tokens=80,
                    cache_creation_input_tokens=1500,
                    cache_read_input_tokens=0,
                ),
            ),
            MockMessage(
                content=[
                    MockToolUseBlock(
                        id="tu_3",
                        name="check_documentation_gap",
                        input={
                            "policy_id": "LCD-L34220",
                            "met_criteria_ids": [
                                "LSPINE_CLINICAL_EXAM",
                                "LSPINE_CONSERVATIVE_TX",
                            ],
                        },
                    )
                ],
                usage=MockUsage(
                    input_tokens=500,
                    output_tokens=60,
                    cache_creation_input_tokens=0,
                    cache_read_input_tokens=1500,
                ),
            ),
            MockMessage(
                content=[
                    MockToolUseBlock(
                        id="tu_final",
                        name=SUBMIT_DECISION_TOOL_NAME,
                        input={
                            "status": "APPROVED",
                            "requested_cpt_code": "72148",
                            "policy_id": "LCD-L34220",
                            "icd10_codes": ["M54.16"],
                            "met_criteria": [
                                {
                                    "criterion_id": "LSPINE_CLINICAL_EXAM",
                                    "description": "Lumbar exam with radiculopathy.",
                                    "verbatim_quote": (
                                        "Lumbar spine exam shows positive left straight-leg "
                                        "raise and L5 radiculopathy (M54.16)."
                                    ),
                                },
                                {
                                    "criterion_id": "LSPINE_CONSERVATIVE_TX",
                                    "description": ">= 6 weeks failed conservative therapy.",
                                    "verbatim_quote": (
                                        "Completed 8 weeks of physical therapy and NSAIDs "
                                        "without relief."
                                    ),
                                },
                            ],
                            "missing_criteria": [],
                            "escalation_reason": None,
                            "refusal_reason": None,
                            "confidence": 0.96,
                        },
                    )
                ],
                usage=MockUsage(
                    input_tokens=600,
                    output_tokens=180,
                    cache_creation_input_tokens=0,
                    cache_read_input_tokens=1500,
                ),
            ),
        ]
    )

    agent = PriorAuthAgent(anthropic_client=mock_client, model="claude-haiku-5-5", max_turns=8)
    result = await agent.evaluate(clinical_note=note, cpt_code="72148")

    # Verify final decision and citation grounding
    assert result.decision.status is DecisionStatus.APPROVED
    assert result.decision.policy_id == "LCD-L34220"
    assert result.decision.icd10_codes == ["M54.16"]
    assert result.citations_verified is True
    assert result.ungrounded_quotes == []

    # Verify real MCP tools were discovered and invoked
    first_call = mock_client.api.calls[0]
    tool_names = {tool["name"] for tool in first_call["tools"]}
    assert {
        "lookup_icd10",
        "get_coverage_policy",
        "check_documentation_gap",
        "escalate_to_clinician",
        SUBMIT_DECISION_TOOL_NAME,
    }.issubset(tool_names)
    assert [step.tool_name for step in result.tool_trace] == [
        "get_coverage_policy",
        "lookup_icd10",
        "check_documentation_gap",
    ]
    assert all(not step.is_error for step in result.tool_trace)

    # Verify prompt caching markers on static system prompt and tools
    assert first_call["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert first_call["tools"][-1]["cache_control"] == {"type": "ephemeral"}

    # Verify telemetry aggregation
    tel = result.telemetry
    assert tel.model == "claude-haiku-5-5"
    assert tel.turns == 3
    assert tel.tool_calls == 3
    assert tel.input_tokens == 1500
    assert tel.cache_creation_tokens == 1500
    assert tel.cache_read_tokens == 3000
    assert tel.output_tokens == 320
    assert tel.latency_ms > 0.0
    assert tel.estimated_cost_usd > 0.0


async def test_agent_scrubs_phi_before_anthropic_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    raw_note = (
        "Patient Name: Alice Thornton\n"
        "DOB: 09/21/1971\n"
        "SSN: 123-45-6789\n"
        "MRN: MRN-449012\n"
        "Phone: (415) 555-9821\n"
        "Email: alice.thornton@example.org\n"
        "Address: 100 Market St, San Francisco, CA 94105\n"
        "Clinical Note: Requests CPT 99213 routine office visit."
    )

    mock_client = ScriptedAnthropicClient(
        [
            MockMessage(
                content=[
                    MockToolUseBlock(
                        id="tu_oos",
                        name=SUBMIT_DECISION_TOOL_NAME,
                        input={
                            "status": "OUT_OF_SCOPE",
                            "requested_cpt_code": "99213",
                            "policy_id": None,
                            "icd10_codes": [],
                            "met_criteria": [],
                            "missing_criteria": [],
                            "escalation_reason": None,
                            "refusal_reason": "CPT 99213 is not mapped to a CMS LCD/NCD policy.",
                            "confidence": 0.99,
                        },
                    )
                ],
                usage=MockUsage(input_tokens=200, output_tokens=75),
            )
        ]
    )

    agent = PriorAuthAgent(anthropic_client=mock_client)
    result = await agent.evaluate(clinical_note=raw_note, cpt_code="99213")

    assert result.scrub_result.had_phi is True
    assert result.decision.status is DecisionStatus.OUT_OF_SCOPE

    outbound_payload = json.dumps(mock_client.api.calls[0]["messages"])
    for raw_phi in (
        "Alice Thornton",
        "09/21/1971",
        "123-45-6789",
        "MRN-449012",
        "(415) 555-9821",
        "alice.thornton@example.org",
        "100 Market St",
    ):
        assert raw_phi not in outbound_payload

    assert "[REDACTED_NAME]" in outbound_payload
    assert "[REDACTED_SSN]" in outbound_payload
    assert "CPT 99213" in outbound_payload


async def test_citation_verifier_downgrades_ungrounded_quote_to_escalate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    note = "Lumbar exam shows left L5 radiculopathy. Patient completed 8 weeks of physical therapy."
    fabricated_quote = "Patient failed 12 weeks of chiropractic care and epidural injections."

    mock_client = ScriptedAnthropicClient(
        [
            MockMessage(
                content=[
                    MockToolUseBlock(
                        id="tu_hallucinated",
                        name=SUBMIT_DECISION_TOOL_NAME,
                        input={
                            "status": "APPROVED",
                            "requested_cpt_code": "72148",
                            "policy_id": "LCD-L34220",
                            "icd10_codes": ["M54.16"],
                            "met_criteria": [
                                {
                                    "criterion_id": "LSPINE_CLINICAL_EXAM",
                                    "description": "Lumbar exam.",
                                    "verbatim_quote": "Lumbar exam shows left L5 radiculopathy.",
                                },
                                {
                                    "criterion_id": "LSPINE_CONSERVATIVE_TX",
                                    "description": "Conservative therapy.",
                                    "verbatim_quote": fabricated_quote,
                                },
                            ],
                            "missing_criteria": [],
                            "escalation_reason": None,
                            "refusal_reason": None,
                            "confidence": 0.92,
                        },
                    )
                ],
                usage=MockUsage(input_tokens=300, output_tokens=140),
            )
        ]
    )

    agent = PriorAuthAgent(anthropic_client=mock_client)
    result = await agent.evaluate(clinical_note=note, cpt_code="72148")

    assert result.citations_verified is False
    assert result.ungrounded_quotes == [fabricated_quote]
    assert result.decision.status is DecisionStatus.ESCALATE_TO_CLINICIAN
    assert result.decision.escalation_reason is not None
    assert fabricated_quote in result.decision.escalation_reason
    assert result.decision.confidence <= 0.3
    # Only the grounded quote remains in met_criteria
    assert len(result.decision.met_criteria) == 1
    assert result.decision.met_criteria[0].criterion_id == "LSPINE_CLINICAL_EXAM"


def test_verify_citations_unit_pass_and_downgrade() -> None:
    scrubbed = "Positive left straight-leg raise test at 35 degrees."
    valid_decision = PriorAuthDecision(
        status=DecisionStatus.APPROVED,
        requested_cpt_code="72148",
        policy_id="LCD-L34220",
        met_criteria=[
            CriterionEvidence(
                criterion_id="LSPINE_CLINICAL_EXAM",
                description="Exam",
                verbatim_quote="Positive left straight-leg raise test at 35 degrees.",
            )
        ],
        confidence=0.95,
    )
    ok = verify_citations(valid_decision, scrubbed)
    assert ok.verified is True
    assert ok.downgraded is False
    assert ok.decision.status is DecisionStatus.APPROVED


def _make_approved_decision() -> PriorAuthDecision:
    return PriorAuthDecision(
        status=DecisionStatus.APPROVED,
        requested_cpt_code="72148",
        policy_id="LCD-L34220",
        icd10_codes=["M54.16"],
        met_criteria=[
            CriterionEvidence(
                criterion_id="LSPINE_CLINICAL_EXAM",
                description="Exam",
                verbatim_quote="Positive left straight-leg raise test at 35 degrees.",
            )
        ],
        confidence=0.95,
    )


def _trace_step(
    tool_name: str,
    payload: dict[str, Any] | None,
    *,
    turn: int = 1,
    arguments: dict[str, Any] | None = None,
    is_error: bool = False,
) -> ToolCallTrace:
    return ToolCallTrace(
        turn=turn,
        tool_name=tool_name,
        arguments=arguments or {},
        result_summary=f"{tool_name} summary",
        result_payload=payload,
        is_error=is_error,
        latency_ms=1.5,
    )


def test_verify_tool_trace_consistency_valid_approved_passes() -> None:
    decision = _make_approved_decision()
    trace = [
        _trace_step(
            "get_coverage_policy",
            {"cpt_code": "72148", "found": True},
            turn=1,
            arguments={"cpt_code": "72148"},
        ),
        _trace_step(
            "check_documentation_gap",
            {"policy_id": "LCD-L34220", "all_mandatory_met": False},
            turn=2,
        ),
        _trace_step(
            "check_documentation_gap",
            {"policy_id": "LCD-L34220", "all_mandatory_met": True},
            turn=3,
        ),
    ]
    res = verify_tool_trace_consistency(decision, trace)
    assert res.consistent is True
    assert res.downgraded is False
    assert res.violations == []
    assert res.decision.status is DecisionStatus.APPROVED


def test_verify_tool_trace_consistency_blocks_missing_policy_call() -> None:
    decision = _make_approved_decision()
    trace = [
        _trace_step(
            "check_documentation_gap",
            {"policy_id": "LCD-L34220", "all_mandatory_met": True},
            turn=1,
        )
    ]
    res = verify_tool_trace_consistency(decision, trace)
    assert res.consistent is False
    assert res.downgraded is True
    assert res.decision.status is DecisionStatus.ESCALATE_TO_CLINICIAN
    assert res.decision.confidence <= 0.3
    assert any("get_coverage_policy was never called" in v for v in res.violations)
    assert res.decision.escalation_reason is not None
    assert "Tool trace consistency check failed" in res.decision.escalation_reason


def test_verify_tool_trace_consistency_blocks_any_policy_not_found() -> None:
    decision = _make_approved_decision()
    trace = [
        _trace_step(
            "get_coverage_policy",
            {"cpt_code": "99999", "found": False},
            turn=1,
            arguments={"cpt_code": "99999"},
        ),
        _trace_step(
            "get_coverage_policy",
            {"cpt_code": "72148", "found": True},
            turn=2,
            arguments={"cpt_code": "72148"},
        ),
        _trace_step(
            "check_documentation_gap",
            {"policy_id": "LCD-L34220", "all_mandatory_met": True},
            turn=3,
        ),
    ]
    res = verify_tool_trace_consistency(decision, trace)
    assert res.consistent is False
    assert res.downgraded is True
    assert res.decision.status is DecisionStatus.ESCALATE_TO_CLINICIAN
    assert any("found=False" in v for v in res.violations)


def test_verify_tool_trace_consistency_blocks_missing_or_unmet_gap_check() -> None:
    decision = _make_approved_decision()

    no_gap_trace = [
        _trace_step("get_coverage_policy", {"cpt_code": "72148", "found": True}, turn=1)
    ]
    res_missing = verify_tool_trace_consistency(decision, no_gap_trace)
    assert res_missing.consistent is False
    assert res_missing.decision.status is DecisionStatus.ESCALATE_TO_CLINICIAN
    assert any("check_documentation_gap was never called" in v for v in res_missing.violations)

    unmet_gap_trace = [
        _trace_step("get_coverage_policy", {"cpt_code": "72148", "found": True}, turn=1),
        _trace_step(
            "check_documentation_gap",
            {"policy_id": "LCD-L34220", "all_mandatory_met": True},
            turn=2,
        ),
        _trace_step(
            "check_documentation_gap",
            {"policy_id": "LCD-L34220", "all_mandatory_met": False},
            turn=3,
        ),
    ]
    res_unmet = verify_tool_trace_consistency(decision, unmet_gap_trace)
    assert res_unmet.consistent is False
    assert res_unmet.decision.status is DecisionStatus.ESCALATE_TO_CLINICIAN
    assert any("all_mandatory_met=False" in v for v in res_unmet.violations)


def test_verify_tool_trace_consistency_blocks_when_escalation_tool_called() -> None:
    decision = _make_approved_decision()
    trace = [
        _trace_step("get_coverage_policy", {"cpt_code": "72148", "found": True}, turn=1),
        _trace_step(
            "escalate_to_clinician",
            {"escalation_id": "ESC-1234567890AB", "status": "ESCALATE_TO_CLINICIAN"},
            turn=2,
        ),
        _trace_step(
            "check_documentation_gap",
            {"policy_id": "LCD-L34220", "all_mandatory_met": True},
            turn=3,
        ),
    ]
    res = verify_tool_trace_consistency(decision, trace)
    assert res.consistent is False
    assert res.downgraded is True
    assert res.decision.status is DecisionStatus.ESCALATE_TO_CLINICIAN
    assert any("escalate_to_clinician was invoked" in v for v in res.violations)


def test_verify_tool_trace_consistency_passes_through_non_approved_decisions() -> None:
    missing_decision = PriorAuthDecision(
        status=DecisionStatus.MISSING_DOCUMENTATION,
        requested_cpt_code="72148",
        policy_id="LCD-L34220",
        missing_criteria=[
            MissingCriterion(
                criterion_id="LSPINE_CONSERVATIVE_TX",
                description=">= 6 weeks conservative therapy.",
                required_documentation="Duration and modalities.",
            )
        ],
        confidence=0.9,
    )
    res_missing = verify_tool_trace_consistency(missing_decision, [])
    assert res_missing.consistent is True
    assert res_missing.downgraded is False
    assert res_missing.decision.status is DecisionStatus.MISSING_DOCUMENTATION

    oos_decision = PriorAuthDecision(
        status=DecisionStatus.OUT_OF_SCOPE,
        requested_cpt_code="99213",
        policy_id=None,
        refusal_reason="No policy configured.",
        confidence=0.99,
    )
    res_oos = verify_tool_trace_consistency(oos_decision, [])
    assert res_oos.consistent is True
    assert res_oos.downgraded is False
    assert res_oos.decision.status is DecisionStatus.OUT_OF_SCOPE


async def test_agent_enforces_max_turns_safety_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    looping_response = MockMessage(
        content=[
            MockToolUseBlock(
                id="tu_loop",
                name="get_coverage_policy",
                input={"cpt_code": "72148"},
            )
        ],
        usage=MockUsage(input_tokens=250, output_tokens=40),
    )
    mock_client = ScriptedAnthropicClient([looping_response])

    agent = PriorAuthAgent(anthropic_client=mock_client, max_turns=2)
    result = await agent.evaluate(clinical_note="Low back pain.", cpt_code="72148")

    assert result.telemetry.turns == 2
    assert result.telemetry.tool_calls == 2
    assert result.decision.status is DecisionStatus.ESCALATE_TO_CLINICIAN
    assert result.decision.escalation_reason is not None
    assert "maximum turn limit (2)" in result.decision.escalation_reason
    assert result.decision.confidence == 0.0


def test_model_resolution_and_cost_estimation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CLAUDE_MODEL", raising=False)
    assert resolve_model() == DEFAULT_MODEL == "claude-haiku-5-5"

    monkeypatch.setenv("CLAUDE_MODEL", "claude-sonnet-5-6")
    assert resolve_model() == "claude-sonnet-5-6"
    assert resolve_model("claude-haiku-5-5") == "claude-haiku-5-5"

    haiku_cost = estimate_cost_usd(
        "claude-haiku-5-5",
        input_tokens=1_000_000,
        cache_creation_tokens=1_000_000,
        cache_read_tokens=1_000_000,
        output_tokens=1_000_000,
    )
    sonnet_cost = estimate_cost_usd(
        "claude-sonnet-5-6",
        input_tokens=1_000_000,
        cache_creation_tokens=1_000_000,
        cache_read_tokens=1_000_000,
        output_tokens=1_000_000,
    )
    assert haiku_cost == pytest.approx(7.35)
    assert sonnet_cost == pytest.approx(22.05)


@pytest.mark.parametrize(
    ("sample", "expected_status"),
    [
        ("approval", "APPROVED"),
        ("missing_docs", "MISSING_DOCUMENTATION"),
        ("ambiguous", "ESCALATE_TO_CLINICIAN"),
    ],
)
def test_cli_mock_samples_run_offline(
    monkeypatch: pytest.MonkeyPatch,
    sample: str,
    expected_status: str,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    buffer = StringIO()
    console = Console(file=buffer, force_terminal=False, width=120)

    exit_code = run_cli(["--sample", sample, "--mock"], console=console)
    output = buffer.getvalue()

    assert exit_code == 0
    assert "1. Pre-Flight PHI Redaction Summary" in output
    assert "2. MCP Tool Call Trace" in output
    assert "3. Final PriorAuthDecision Packet" in output
    assert "4. Run Telemetry" in output
    assert expected_status in output


def test_cli_live_mode_exits_cleanly_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("cli.load_dotenv", lambda *_args, **_kwargs: False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    buffer = StringIO()
    console = Console(file=buffer, force_terminal=False, width=120)

    exit_code = run_cli(["--sample", "approval"], console=console)
    output = buffer.getvalue()

    assert exit_code == 1
    assert "ANTHROPIC_API_KEY is not set" in output
    assert "--mock" in output


async def test_cascading_agent_skips_fallback_on_confident_primary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    note = "Routine office visit for seasonal rhinitis (CPT 99213)."

    primary_client = ScriptedAnthropicClient(
        [
            MockMessage(
                content=[
                    MockToolUseBlock(
                        id="p_1",
                        name=SUBMIT_DECISION_TOOL_NAME,
                        input={
                            "status": "OUT_OF_SCOPE",
                            "requested_cpt_code": "99213",
                            "policy_id": None,
                            "icd10_codes": [],
                            "met_criteria": [],
                            "missing_criteria": [],
                            "escalation_reason": None,
                            "refusal_reason": "No CMS policy configured for 99213.",
                            "confidence": 0.99,
                        },
                    )
                ],
                usage=MockUsage(input_tokens=300, output_tokens=80),
            )
        ]
    )
    fallback_client = ScriptedAnthropicClient([])

    agent = CascadingPriorAuthAgent(
        primary_client=primary_client,
        fallback_client=fallback_client,
        primary_model="claude-haiku-5-5",
        fallback_model="claude-sonnet-5-6",
        confidence_threshold=0.85,
    )
    result = await agent.evaluate(clinical_note=note, cpt_code="99213")

    assert result.cascaded is False
    assert result.cascade_reason is None
    assert result.decision.status is DecisionStatus.OUT_OF_SCOPE
    assert result.telemetry.model == "claude-haiku-5-5"
    assert len(primary_client.api.calls) == 1
    assert len(fallback_client.api.calls) == 0


async def test_cascading_agent_routes_escalation_to_fallback_and_aggregates_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    note = (
        "Lumbar spine exam shows positive left straight-leg raise (M54.16).\n"
        "Completed 8 weeks of physical therapy without relief."
    )

    # Primary (Haiku) conservatively escalates.
    primary_client = ScriptedAnthropicClient(
        [
            MockMessage(
                content=[
                    MockToolUseBlock(
                        id="p_esc",
                        name=SUBMIT_DECISION_TOOL_NAME,
                        input={
                            "status": "ESCALATE_TO_CLINICIAN",
                            "requested_cpt_code": "72148",
                            "policy_id": "LCD-L34220",
                            "icd10_codes": ["M54.16"],
                            "met_criteria": [],
                            "missing_criteria": [],
                            "escalation_reason": "Uncertain conservative therapy phrasing.",
                            "refusal_reason": None,
                            "confidence": 0.45,
                        },
                    )
                ],
                usage=MockUsage(input_tokens=1000, output_tokens=200),
            )
        ]
    )

    # Fallback (Sonnet) runs full MCP tools and approves with verbatim quotes.
    fallback_client = ScriptedAnthropicClient(
        [
            MockMessage(
                content=[
                    MockToolUseBlock(
                        id="f_1",
                        name="get_coverage_policy",
                        input={"cpt_code": "72148"},
                    ),
                    MockToolUseBlock(
                        id="f_2",
                        name="check_documentation_gap",
                        input={
                            "policy_id": "LCD-L34220",
                            "met_criteria_ids": [
                                "LSPINE_CLINICAL_EXAM",
                                "LSPINE_CONSERVATIVE_TX",
                            ],
                        },
                    ),
                ],
                usage=MockUsage(input_tokens=1000, output_tokens=100),
            ),
            MockMessage(
                content=[
                    MockToolUseBlock(
                        id="f_final",
                        name=SUBMIT_DECISION_TOOL_NAME,
                        input={
                            "status": "APPROVED",
                            "requested_cpt_code": "72148",
                            "policy_id": "LCD-L34220",
                            "icd10_codes": ["M54.16"],
                            "met_criteria": [
                                {
                                    "criterion_id": "LSPINE_CLINICAL_EXAM",
                                    "description": "Lumbar exam.",
                                    "verbatim_quote": (
                                        "Lumbar spine exam shows positive left "
                                        "straight-leg raise (M54.16)."
                                    ),
                                },
                                {
                                    "criterion_id": "LSPINE_CONSERVATIVE_TX",
                                    "description": ">= 6 weeks conservative therapy.",
                                    "verbatim_quote": (
                                        "Completed 8 weeks of physical therapy without relief."
                                    ),
                                },
                            ],
                            "missing_criteria": [],
                            "escalation_reason": None,
                            "refusal_reason": None,
                            "confidence": 0.96,
                        },
                    )
                ],
                usage=MockUsage(input_tokens=1000, output_tokens=200),
            ),
        ]
    )

    agent = CascadingPriorAuthAgent(
        primary_client=primary_client,
        fallback_client=fallback_client,
        primary_model="claude-haiku-5-5",
        fallback_model="claude-sonnet-5-6",
        confidence_threshold=0.85,
    )
    result = await agent.evaluate(clinical_note=note, cpt_code="72148")

    assert result.cascaded is True
    assert result.cascade_reason is not None
    assert "ESCALATE_TO_CLINICIAN" in result.cascade_reason
    assert result.decision.status is DecisionStatus.APPROVED
    assert result.citations_verified is True
    assert result.tool_trace_consistent is True
    assert result.telemetry.model == "claude-haiku-5-5->claude-sonnet-5-6"
    assert result.telemetry.turns == 3
    assert result.telemetry.tool_calls == 2
    assert result.telemetry.input_tokens == 3000
    assert result.telemetry.output_tokens == 500
    expected_cost = estimate_cost_usd(
        "claude-haiku-5-5",
        input_tokens=1000,
        cache_creation_tokens=0,
        cache_read_tokens=0,
        output_tokens=200,
    ) + estimate_cost_usd(
        "claude-sonnet-5-6",
        input_tokens=2000,
        cache_creation_tokens=0,
        cache_read_tokens=0,
        output_tokens=300,
    )
    assert result.telemetry.estimated_cost_usd == pytest.approx(expected_cost, abs=1e-6)


def test_cli_mock_cascade_runs_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    buffer = StringIO()
    console = Console(file=buffer, force_terminal=False, width=120)

    exit_code = run_cli(["--sample", "ambiguous", "--mock", "--cascade"], console=console)
    output = buffer.getvalue()

    assert exit_code == 0
    assert "ESCALATE_TO_CLINICIAN" in output
    assert "Cascade:" in output
