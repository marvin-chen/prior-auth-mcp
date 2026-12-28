"""Unit tests for strict Pydantic v2 schemas and clinical decision invariants."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agent.schemas import (
    CoveragePolicy,
    CriterionEvidence,
    DecisionStatus,
    MissingCriterion,
    PolicyCriterion,
    PriorAuthDecision,
    RequirementGroup,
)


def _sample_evidence() -> CriterionEvidence:
    return CriterionEvidence(
        criterion_id="LSPINE_CONSERVATIVE_TX",
        description="At least 6 weeks of conservative therapy without relief.",
        verbatim_quote=(
            "Completed 8 weeks of supervised physical therapy and oral NSAIDs without relief."
        ),
    )


def _sample_missing() -> MissingCriterion:
    return MissingCriterion(
        criterion_id="LSPINE_CONSERVATIVE_TX",
        description="Failure of >= 6 weeks conservative therapy.",
        required_documentation="Document duration and modalities of conservative care.",
        group_id="medical_necessity_pathway",
    )


def test_approved_decision_valid_and_citation_grounding() -> None:
    note = (
        "58-year-old female with persistent L5 radiculopathy on exam. "
        "Completed 8 weeks of supervised physical therapy and oral NSAIDs without relief."
    )
    decision = PriorAuthDecision(
        status=DecisionStatus.APPROVED,
        requested_cpt_code="72148",
        policy_id="lcd-l34220",
        icd10_codes=["m54.16"],
        met_criteria=[_sample_evidence()],
        confidence=0.95,
    )

    assert decision.policy_id == "LCD-L34220"
    assert decision.icd10_codes == ["M54.16"]
    assert decision.all_citations_grounded(note) is True
    assert decision.find_ungrounded_quotes(note) == []


def test_citation_grounding_detects_paraphrased_or_hallucinated_quote() -> None:
    note = "Patient tried physical therapy for 2 weeks."
    decision = PriorAuthDecision(
        status=DecisionStatus.APPROVED,
        requested_cpt_code="72148",
        policy_id="LCD-L34220",
        met_criteria=[_sample_evidence()],
        confidence=0.8,
    )

    assert decision.all_citations_grounded(note) is False
    assert decision.find_ungrounded_quotes(note) == [_sample_evidence().verbatim_quote]


def test_approved_decision_rejects_missing_criteria_or_missing_policy() -> None:
    with pytest.raises(ValidationError, match="cannot have missing_criteria"):
        PriorAuthDecision(
            status=DecisionStatus.APPROVED,
            requested_cpt_code="72148",
            policy_id="LCD-L34220",
            met_criteria=[_sample_evidence()],
            missing_criteria=[_sample_missing()],
            confidence=0.9,
        )

    with pytest.raises(ValidationError, match="must include a policy_id"):
        PriorAuthDecision(
            status=DecisionStatus.APPROVED,
            requested_cpt_code="72148",
            met_criteria=[_sample_evidence()],
            confidence=0.9,
        )

    with pytest.raises(ValidationError, match="at least one met criterion"):
        PriorAuthDecision(
            status=DecisionStatus.APPROVED,
            requested_cpt_code="72148",
            policy_id="LCD-L34220",
            confidence=0.9,
        )


def test_missing_documentation_invariants() -> None:
    decision = PriorAuthDecision(
        status=DecisionStatus.MISSING_DOCUMENTATION,
        requested_cpt_code="72148",
        policy_id="LCD-L34220",
        missing_criteria=[_sample_missing()],
        confidence=0.91,
    )
    assert decision.status is DecisionStatus.MISSING_DOCUMENTATION

    with pytest.raises(ValidationError, match="at least one missing criterion"):
        PriorAuthDecision(
            status=DecisionStatus.MISSING_DOCUMENTATION,
            requested_cpt_code="72148",
            policy_id="LCD-L34220",
            confidence=0.8,
        )


def test_escalate_and_out_of_scope_invariants() -> None:
    escalated = PriorAuthDecision(
        status=DecisionStatus.ESCALATE_TO_CLINICIAN,
        requested_cpt_code="E0601",
        policy_id="NCD-240.4",
        escalation_reason="Conflicting AHI values reported in HPI (18/hr) vs sleep report (4/hr).",
        confidence=0.65,
    )
    assert escalated.status is DecisionStatus.ESCALATE_TO_CLINICIAN

    with pytest.raises(ValidationError, match="must include escalation_reason"):
        PriorAuthDecision(
            status=DecisionStatus.ESCALATE_TO_CLINICIAN,
            requested_cpt_code="E0601",
            confidence=0.5,
        )

    refused = PriorAuthDecision(
        status=DecisionStatus.OUT_OF_SCOPE,
        requested_cpt_code="99213",
        refusal_reason="No CMS coverage policy configured for CPT 99213.",
        confidence=1.0,
    )
    assert refused.policy_id is None

    with pytest.raises(ValidationError, match="must not reference a policy_id"):
        PriorAuthDecision(
            status=DecisionStatus.OUT_OF_SCOPE,
            requested_cpt_code="99213",
            policy_id="LCD-L34220",
            refusal_reason="Unsupported code.",
            confidence=1.0,
        )


def test_strict_model_forbids_extra_fields_and_enforces_confidence_bounds() -> None:
    with pytest.raises(ValidationError):
        PriorAuthDecision.model_validate(
            {
                "status": "OUT_OF_SCOPE",
                "requested_cpt_code": "99999",
                "refusal_reason": "Invalid CPT.",
                "confidence": 1.0,
                "unexpected_extra": "nope",
            }
        )

    with pytest.raises(ValidationError):
        PriorAuthDecision(
            status=DecisionStatus.OUT_OF_SCOPE,
            requested_cpt_code="99999",
            refusal_reason="Invalid CPT.",
            confidence=1.5,
        )


def test_coverage_policy_rejects_unknown_group_criterion_and_duplicates() -> None:
    base_criterion = PolicyCriterion(
        criterion_id="C1",
        description="Criterion 1",
        required_documentation="Doc 1",
    )

    with pytest.raises(ValidationError, match="unknown criterion IDs"):
        CoveragePolicy(
            policy_id="LCD-TEST",
            title="Test Policy",
            policy_type="LCD",
            source_url="https://example.com",
            effective_date="2024-01-01",
            cpt_codes=["72148"],
            covered_icd10_codes=["M54.50"],
            criteria=[base_criterion],
            requirement_groups=[
                RequirementGroup(
                    group_id="g1",
                    description="Group 1",
                    logic="ALL",
                    criteria_ids=["C1", "DOES_NOT_EXIST"],
                )
            ],
        )

    with pytest.raises(ValidationError, match="Duplicate criterion_id"):
        CoveragePolicy(
            policy_id="LCD-TEST",
            title="Test Policy",
            policy_type="LCD",
            source_url="https://example.com",
            effective_date="2024-01-01",
            cpt_codes=["72148"],
            covered_icd10_codes=["M54.50"],
            criteria=[base_criterion, base_criterion],
            requirement_groups=[
                RequirementGroup(
                    group_id="g1",
                    description="Group 1",
                    logic="ALL",
                    criteria_ids=["C1"],
                )
            ],
        )
