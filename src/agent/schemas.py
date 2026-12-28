"""Strict Pydantic v2 data models for prior-authorization policies, tools, and decisions."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    """Base schema forbidding unknown fields and trimming surrounding whitespace."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class DecisionStatus(StrEnum):
    """Supported prior-authorization outcomes."""

    APPROVED = "APPROVED"
    MISSING_DOCUMENTATION = "MISSING_DOCUMENTATION"
    ESCALATE_TO_CLINICIAN = "ESCALATE_TO_CLINICIAN"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"


class ICD10Code(StrictModel):
    """A single ICD-10-CM diagnostic code entry."""

    code: str = Field(min_length=3, max_length=10)
    description: str = Field(min_length=1)
    category: str = Field(min_length=1)

    @field_validator("code")
    @classmethod
    def _normalize_code(cls, value: str) -> str:
        return value.upper()


class ICD10LookupResult(StrictModel):
    """Structured output returned by the `lookup_icd10` MCP tool."""

    query: str
    matches: list[ICD10Code] = Field(default_factory=list)
    total_matches: int = Field(ge=0)


class PolicyCriterion(StrictModel):
    """An individual medical necessity criterion within a CMS coverage policy."""

    criterion_id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    required_documentation: str = Field(min_length=1)


class RequirementGroup(StrictModel):
    """Logical grouping of criteria (ALL required vs. ANY one pathway required)."""

    group_id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    logic: Literal["ALL", "ANY"]
    criteria_ids: list[str] = Field(min_length=1)


class CoveragePolicy(StrictModel):
    """Structured CMS Local or National Coverage Determination (LCD/NCD)."""

    policy_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    policy_type: Literal["LCD", "NCD"]
    source_url: str = Field(min_length=1)
    effective_date: str = Field(min_length=1)
    cpt_codes: list[str] = Field(min_length=1)
    covered_icd10_codes: list[str] = Field(min_length=1)
    criteria: list[PolicyCriterion] = Field(min_length=1)
    requirement_groups: list[RequirementGroup] = Field(min_length=1)

    @field_validator("policy_id")
    @classmethod
    def _normalize_policy_id(cls, value: str) -> str:
        return value.upper()

    @field_validator("cpt_codes", "covered_icd10_codes")
    @classmethod
    def _normalize_codes(cls, values: list[str]) -> list[str]:
        return [code.strip().upper() for code in values]

    @model_validator(mode="after")
    def _validate_criteria_integrity(self) -> CoveragePolicy:
        seen_ids: set[str] = set()
        for criterion in self.criteria:
            if criterion.criterion_id in seen_ids:
                msg = f"Duplicate criterion_id '{criterion.criterion_id}' in {self.policy_id}"
                raise ValueError(msg)
            seen_ids.add(criterion.criterion_id)

        for group in self.requirement_groups:
            unknown = [cid for cid in group.criteria_ids if cid not in seen_ids]
            if unknown:
                msg = (
                    f"Requirement group '{group.group_id}' in {self.policy_id} references "
                    f"unknown criterion IDs: {unknown}"
                )
                raise ValueError(msg)
        return self

    def criteria_by_id(self) -> dict[str, PolicyCriterion]:
        """Return a lookup dictionary keyed by criterion_id."""
        return {criterion.criterion_id: criterion for criterion in self.criteria}


class PolicyLookupResult(StrictModel):
    """Structured output returned by the `get_coverage_policy` MCP tool."""

    cpt_code: str
    found: bool
    policy: CoveragePolicy | None = None
    message: str


class MissingCriterion(StrictModel):
    """A mandatory or pathway medical necessity criterion missing from the clinical note."""

    criterion_id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    required_documentation: str = Field(min_length=1)
    group_id: str | None = None


class UnsatisfiedGroup(StrictModel):
    """A requirement group whose logical condition (ALL or ANY) is not satisfied."""

    group_id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    logic: Literal["ALL", "ANY"]
    missing_criteria_ids: list[str] = Field(min_length=1)


class DocumentationGapResult(StrictModel):
    """Deterministic coverage gap check output from `check_documentation_gap`."""

    policy_id: str
    policy_found: bool
    all_mandatory_met: bool
    met_criteria_ids: list[str] = Field(default_factory=list)
    missing_criteria: list[MissingCriterion] = Field(default_factory=list)
    unsatisfied_groups: list[UnsatisfiedGroup] = Field(default_factory=list)
    unrecognized_criteria_ids: list[str] = Field(default_factory=list)
    message: str


class EscalationPacket(StrictModel):
    """Human-in-the-loop handoff packet produced by `escalate_to_clinician`."""

    escalation_id: str = Field(min_length=1)
    status: Literal[DecisionStatus.ESCALATE_TO_CLINICIAN] = DecisionStatus.ESCALATE_TO_CLINICIAN
    reason: str = Field(min_length=1)
    missing_fields: list[str] = Field(default_factory=list)
    requires_human_review: bool = True
    created_at: str = Field(min_length=1)


class CriterionEvidence(StrictModel):
    """A satisfied medical necessity criterion backed by a verbatim clinical quote."""

    criterion_id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    verbatim_quote: str = Field(min_length=1)


class PriorAuthDecision(StrictModel):
    """Final strictly typed prior-authorization decision packet."""

    status: DecisionStatus
    requested_cpt_code: str = Field(min_length=1)
    policy_id: str | None = None
    icd10_codes: list[str] = Field(default_factory=list)
    met_criteria: list[CriterionEvidence] = Field(default_factory=list)
    missing_criteria: list[MissingCriterion] = Field(default_factory=list)
    escalation_reason: str | None = None
    refusal_reason: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("requested_cpt_code")
    @classmethod
    def _normalize_cpt(cls, value: str) -> str:
        return value.upper()

    @field_validator("policy_id")
    @classmethod
    def _normalize_policy_id(cls, value: str | None) -> str | None:
        return value.upper() if value is not None else None

    @field_validator("icd10_codes")
    @classmethod
    def _normalize_icd10(cls, values: list[str]) -> list[str]:
        return [code.strip().upper() for code in values]

    @model_validator(mode="after")
    def _validate_decision_invariants(self) -> PriorAuthDecision:
        if self.status is DecisionStatus.APPROVED:
            if not self.policy_id:
                raise ValueError("APPROVED decision must include a policy_id.")
            if not self.met_criteria:
                raise ValueError("APPROVED decision must include at least one met criterion.")
            if self.missing_criteria:
                raise ValueError("APPROVED decision cannot have missing_criteria.")
            if self.escalation_reason is not None or self.refusal_reason is not None:
                raise ValueError(
                    "APPROVED decision cannot set escalation_reason or refusal_reason."
                )

        elif self.status is DecisionStatus.MISSING_DOCUMENTATION:
            if not self.policy_id:
                raise ValueError("MISSING_DOCUMENTATION decision must include a policy_id.")
            if not self.missing_criteria:
                raise ValueError(
                    "MISSING_DOCUMENTATION decision must list at least one missing criterion."
                )
            if self.escalation_reason is not None or self.refusal_reason is not None:
                raise ValueError(
                    "MISSING_DOCUMENTATION decision cannot set escalation_reason or refusal_reason."
                )

        elif self.status is DecisionStatus.ESCALATE_TO_CLINICIAN:
            if not self.escalation_reason:
                raise ValueError("ESCALATE_TO_CLINICIAN decision must include escalation_reason.")
            if self.refusal_reason is not None:
                raise ValueError("ESCALATE_TO_CLINICIAN decision cannot set refusal_reason.")

        elif self.status is DecisionStatus.OUT_OF_SCOPE:
            if self.policy_id is not None:
                raise ValueError("OUT_OF_SCOPE decision must not reference a policy_id.")
            if not self.refusal_reason:
                raise ValueError("OUT_OF_SCOPE decision must include refusal_reason.")
            if self.met_criteria or self.missing_criteria:
                raise ValueError(
                    "OUT_OF_SCOPE decision cannot contain met_criteria or missing_criteria."
                )
            if self.escalation_reason is not None:
                raise ValueError("OUT_OF_SCOPE decision cannot set escalation_reason.")

        return self

    def find_ungrounded_quotes(self, source_note: str) -> list[str]:
        """Return any `verbatim_quote` strings that do not appear verbatim in `source_note`."""
        return [
            evidence.verbatim_quote
            for evidence in self.met_criteria
            if evidence.verbatim_quote not in source_note
        ]

    def all_citations_grounded(self, source_note: str) -> bool:
        """Return True iff every cited verbatim quote appears verbatim in `source_note`."""
        return len(self.find_ungrounded_quotes(source_note)) == 0
