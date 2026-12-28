"""Deterministic local JSON repository for CMS coverage policies and ICD-10-CM codes."""

from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import TypeAdapter

from agent.schemas import (
    CoveragePolicy,
    DocumentationGapResult,
    ICD10Code,
    ICD10LookupResult,
    MissingCriterion,
    PolicyLookupResult,
    UnsatisfiedGroup,
)

DEFAULT_DATA_DIR: Path = Path(__file__).resolve().parents[2] / "data"

# Valid 5-character CPT (00000, 0000A/F/M/T/U) or HCPCS Level II (A0000-V9999)
_CPT_HCPCS_PATTERN = re.compile(r"^(?:[0-9]{5}|[A-V][0-9]{4}|[0-9]{4}[A-Z])$")

_ICD10_LIST_ADAPTER: TypeAdapter[list[ICD10Code]] = TypeAdapter(list[ICD10Code])


class PolicyStore:
    """In-memory deterministic store loaded from validated JSON policy and ICD-10 files."""

    def __init__(self, data_dir: Path | None = None) -> None:
        self._data_dir = (data_dir or DEFAULT_DATA_DIR).resolve()
        self._policies_by_id: dict[str, CoveragePolicy] = {}
        self._policies_by_cpt: dict[str, CoveragePolicy] = {}
        self._icd10_codes: list[ICD10Code] = []

        self._load_policies()
        self._load_icd10_codes()

    @property
    def data_dir(self) -> Path:
        """Directory containing `policies/` and `icd10_codes.json`."""
        return self._data_dir

    def _load_policies(self) -> None:
        policies_dir = self._data_dir / "policies"
        if not policies_dir.is_dir():
            msg = f"Policies directory not found: {policies_dir}"
            raise FileNotFoundError(msg)

        for path in sorted(policies_dir.glob("*.json")):
            raw = json.loads(path.read_text(encoding="utf-8"))
            policy = CoveragePolicy.model_validate(raw)

            if policy.policy_id in self._policies_by_id:
                msg = f"Duplicate policy_id '{policy.policy_id}' in {path}"
                raise ValueError(msg)
            self._policies_by_id[policy.policy_id] = policy

            for cpt in policy.cpt_codes:
                if cpt in self._policies_by_cpt:
                    existing = self._policies_by_cpt[cpt].policy_id
                    msg = (
                        f"CPT/HCPCS code '{cpt}' is mapped to multiple policies: "
                        f"{existing} and {policy.policy_id}"
                    )
                    raise ValueError(msg)
                self._policies_by_cpt[cpt] = policy

    def _load_icd10_codes(self) -> None:
        icd10_path = self._data_dir / "icd10_codes.json"
        if not icd10_path.is_file():
            msg = f"ICD-10 lookup table not found: {icd10_path}"
            raise FileNotFoundError(msg)

        raw = json.loads(icd10_path.read_text(encoding="utf-8"))
        self._icd10_codes = _ICD10_LIST_ADAPTER.validate_python(raw)

    def list_policies(self) -> list[CoveragePolicy]:
        """Return all loaded CMS coverage policies sorted by policy_id."""
        return [self._policies_by_id[pid] for pid in sorted(self._policies_by_id)]

    def lookup_icd10(self, query: str, limit: int = 10) -> ICD10LookupResult:
        """Search and validate ICD-10-CM codes by exact code, prefix, or description tokens."""
        cleaned = query.strip()
        if not cleaned or limit <= 0:
            return ICD10LookupResult(query=cleaned, matches=[], total_matches=0)

        norm_code_query = cleaned.upper().replace(".", "")
        lower_query = cleaned.lower()
        query_tokens = [token for token in re.split(r"\s+", lower_query) if token]

        exact_matches: list[ICD10Code] = []
        prefix_matches: list[ICD10Code] = []
        text_matches: list[ICD10Code] = []

        for entry in self._icd10_codes:
            norm_entry_code = entry.code.replace(".", "")
            if norm_entry_code == norm_code_query:
                exact_matches.append(entry)
            elif norm_entry_code.startswith(norm_code_query):
                prefix_matches.append(entry)
            else:
                haystack = f"{entry.code} {entry.description} {entry.category}".lower()
                if lower_query in haystack or all(token in haystack for token in query_tokens):
                    text_matches.append(entry)

        ordered = exact_matches + prefix_matches + text_matches
        return ICD10LookupResult(
            query=cleaned,
            matches=ordered[:limit],
            total_matches=len(ordered),
        )

    def get_coverage_policy(self, cpt_code: str) -> PolicyLookupResult:
        """Return the CMS coverage policy for a CPT/HCPCS code or a clean out-of-scope result."""
        normalized = cpt_code.strip().upper()
        if not _CPT_HCPCS_PATTERN.match(normalized):
            return PolicyLookupResult(
                cpt_code=normalized,
                found=False,
                policy=None,
                message=(
                    f"Invalid CPT/HCPCS code format: '{normalized}'. Expected a 5-character "
                    "CPT or Level II HCPCS code (e.g., 72148, E0601)."
                ),
            )

        policy = self._policies_by_cpt.get(normalized)
        if policy is None:
            return PolicyLookupResult(
                cpt_code=normalized,
                found=False,
                policy=None,
                message=(
                    f"No CMS coverage policy configured for CPT/HCPCS code '{normalized}'. "
                    "This procedure is out of scope for automated coverage verification."
                ),
            )

        return PolicyLookupResult(
            cpt_code=normalized,
            found=True,
            policy=policy,
            message=f"Found {policy.policy_type} policy {policy.policy_id}: {policy.title}.",
        )

    def check_documentation_gap(
        self,
        policy_id: str,
        met_criteria_ids: list[str],
    ) -> DocumentationGapResult:
        """Deterministically evaluate met criteria against a policy's requirement groups."""
        normalized_id = policy_id.strip().upper()
        policy = self._policies_by_id.get(normalized_id)
        if policy is None:
            return DocumentationGapResult(
                policy_id=normalized_id,
                policy_found=False,
                all_mandatory_met=False,
                met_criteria_ids=[],
                missing_criteria=[],
                unsatisfied_groups=[],
                unrecognized_criteria_ids=[],
                message=f"Unknown policy_id '{normalized_id}'.",
            )

        criteria_map = policy.criteria_by_id()
        deduped_input: list[str] = list(
            dict.fromkeys(cid.strip() for cid in met_criteria_ids if cid.strip())
        )
        valid_met: list[str] = [cid for cid in deduped_input if cid in criteria_map]
        unrecognized: list[str] = [cid for cid in deduped_input if cid not in criteria_map]
        valid_met_set = set(valid_met)

        missing_criteria: list[MissingCriterion] = []
        unsatisfied_groups: list[UnsatisfiedGroup] = []

        for group in policy.requirement_groups:
            if group.logic == "ALL":
                group_missing = [cid for cid in group.criteria_ids if cid not in valid_met_set]
                if group_missing:
                    unsatisfied_groups.append(
                        UnsatisfiedGroup(
                            group_id=group.group_id,
                            description=group.description,
                            logic=group.logic,
                            missing_criteria_ids=group_missing,
                        )
                    )
                    for cid in group_missing:
                        criterion = criteria_map[cid]
                        missing_criteria.append(
                            MissingCriterion(
                                criterion_id=criterion.criterion_id,
                                description=criterion.description,
                                required_documentation=criterion.required_documentation,
                                group_id=group.group_id,
                            )
                        )
            else:
                # ANY pathway group: satisfied if at least one criterion in the group is met.
                if not any(cid in valid_met_set for cid in group.criteria_ids):
                    unsatisfied_groups.append(
                        UnsatisfiedGroup(
                            group_id=group.group_id,
                            description=group.description,
                            logic=group.logic,
                            missing_criteria_ids=list(group.criteria_ids),
                        )
                    )
                    for cid in group.criteria_ids:
                        criterion = criteria_map[cid]
                        missing_criteria.append(
                            MissingCriterion(
                                criterion_id=criterion.criterion_id,
                                description=criterion.description,
                                required_documentation=criterion.required_documentation,
                                group_id=group.group_id,
                            )
                        )

        all_mandatory_met = len(unsatisfied_groups) == 0
        if all_mandatory_met:
            message = f"All mandatory coverage criteria for {policy.policy_id} are satisfied."
        else:
            missing_ids = ", ".join(m.criterion_id for m in missing_criteria)
            message = (
                f"Documentation gap detected for {policy.policy_id}: "
                f"{len(unsatisfied_groups)} unsatisfied group(s) ({missing_ids})."
            )

        return DocumentationGapResult(
            policy_id=policy.policy_id,
            policy_found=True,
            all_mandatory_met=all_mandatory_met,
            met_criteria_ids=valid_met,
            missing_criteria=missing_criteria,
            unsatisfied_groups=unsatisfied_groups,
            unrecognized_criteria_ids=unrecognized,
            message=message,
        )
