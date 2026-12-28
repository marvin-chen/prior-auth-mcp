"""Unit and integration tests for PolicyStore and the MCPServer prior-auth server."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from mcp.types import CallToolResult, TextContent

from agent.schemas import DecisionStatus
from mcp_server.server import build_escalation_packet, create_server
from mcp_server.store import PolicyStore


def _extract_mcp_payload(raw_result: Any) -> dict[str, Any]:
    """Extract the structured JSON payload from an MCP `CallToolResult`."""
    assert isinstance(raw_result, CallToolResult)
    if raw_result.structured_content is not None:
        return dict(raw_result.structured_content)
    assert raw_result.content
    first = raw_result.content[0]
    assert isinstance(first, TextContent)
    return dict(json.loads(first.text))


def test_policy_store_loads_seeded_cms_policies() -> None:
    store = PolicyStore()
    policies = store.list_policies()
    policy_ids = {p.policy_id for p in policies}

    assert len(policies) >= 5
    assert {"LCD-L34220", "NCD-240.4", "LCD-L36715", "LCD-L36575", "LCD-L39015"}.issubset(
        policy_ids
    )


def test_lookup_icd10_exact_prefix_and_keyword_matching() -> None:
    store = PolicyStore()

    exact = store.lookup_icd10("m5450")
    assert exact.total_matches >= 1
    assert exact.matches[0].code == "M54.50"

    prefix = store.lookup_icd10("M17")
    assert prefix.total_matches >= 4
    assert all(m.code.startswith("M17") for m in prefix.matches)

    keyword = store.lookup_icd10("obstructive sleep apnea")
    assert any(m.code == "G47.33" for m in keyword.matches)

    empty = store.lookup_icd10("   ")
    assert empty.total_matches == 0
    assert empty.matches == []


def test_get_coverage_policy_found_out_of_scope_and_invalid_format() -> None:
    store = PolicyStore()

    found = store.get_coverage_policy("72148")
    assert found.found is True
    assert found.policy is not None
    assert found.policy.policy_id == "LCD-L34220"

    hcpcs = store.get_coverage_policy("e0601")
    assert hcpcs.found is True
    assert hcpcs.policy is not None
    assert hcpcs.policy.policy_id == "NCD-240.4"

    unmapped = store.get_coverage_policy("99213")
    assert unmapped.found is False
    assert unmapped.policy is None
    assert "out of scope" in unmapped.message.lower()

    invalid = store.get_coverage_policy("NOT_A_CODE")
    assert invalid.found is False
    assert invalid.policy is None
    assert "invalid" in invalid.message.lower()


def test_check_documentation_gap_lumbar_mri_pathways() -> None:
    store = PolicyStore()

    # Pathway 1: clinical exam + >= 6 weeks conservative therapy -> satisfied
    conservative_ok = store.check_documentation_gap(
        "LCD-L34220",
        ["LSPINE_CLINICAL_EXAM", "LSPINE_CONSERVATIVE_TX"],
    )
    assert conservative_ok.policy_found is True
    assert conservative_ok.all_mandatory_met is True
    assert conservative_ok.missing_criteria == []

    # Pathway 2: clinical exam + red flags (no 6-week conservative trial) -> satisfied
    red_flag_ok = store.check_documentation_gap(
        "LCD-L34220",
        ["LSPINE_CLINICAL_EXAM", "LSPINE_RED_FLAGS"],
    )
    assert red_flag_ok.all_mandatory_met is True
    assert red_flag_ok.unsatisfied_groups == []

    # Missing pathway: clinical exam documented, neither conservative tx nor red flags
    missing_pathway = store.check_documentation_gap("LCD-L34220", ["LSPINE_CLINICAL_EXAM"])
    assert missing_pathway.all_mandatory_met is False
    assert len(missing_pathway.unsatisfied_groups) == 1
    assert missing_pathway.unsatisfied_groups[0].group_id == "medical_necessity_pathway"
    missing_ids = {m.criterion_id for m in missing_pathway.missing_criteria}
    assert missing_ids == {"LSPINE_CONSERVATIVE_TX", "LSPINE_RED_FLAGS"}


def test_check_documentation_gap_tka_all_required_and_unrecognized_ids() -> None:
    store = PolicyStore()

    gap = store.check_documentation_gap(
        "LCD-L36575",
        ["TKA_RADIOGRAPHIC_OA", "TKA_FUNCTIONAL_LIMITATION", "BOGUS_CRITERION"],
    )
    assert gap.policy_found is True
    assert gap.all_mandatory_met is False
    assert gap.unrecognized_criteria_ids == ["BOGUS_CRITERION"]
    missing_ids = {m.criterion_id for m in gap.missing_criteria}
    assert missing_ids == {"TKA_CONSERVATIVE_TX_3MO", "TKA_SURGICAL_CANDIDATE"}

    unknown_policy = store.check_documentation_gap("LCD-99999", ["C1"])
    assert unknown_policy.policy_found is False
    assert unknown_policy.all_mandatory_met is False


def test_build_escalation_packet_and_validation() -> None:
    packet = build_escalation_packet(
        reason="Conflicting sleep study AHI values across progress note and lab summary.",
        missing_fields=["verified_ahi_value", "verified_ahi_value", "sleep_study_date"],
    )
    assert packet.status is DecisionStatus.ESCALATE_TO_CLINICIAN
    assert packet.escalation_id.startswith("ESC-")
    assert packet.missing_fields == ["verified_ahi_value", "sleep_study_date"]
    assert packet.requires_human_review is True

    with pytest.raises(ValueError, match="non-empty"):
        build_escalation_packet(reason="   ", missing_fields=[])


def test_policy_store_rejects_conflicting_cpt_mappings(tmp_path: Path) -> None:
    policies_dir = tmp_path / "policies"
    policies_dir.mkdir()
    (tmp_path / "icd10_codes.json").write_text("[]", encoding="utf-8")

    policy_template = {
        "policy_id": "LCD-1",
        "title": "Policy One",
        "policy_type": "LCD",
        "source_url": "https://example.com/1",
        "effective_date": "2024-01-01",
        "cpt_codes": ["72148"],
        "covered_icd10_codes": ["M54.50"],
        "criteria": [
            {"criterion_id": "C1", "description": "Desc", "required_documentation": "Doc"}
        ],
        "requirement_groups": [
            {"group_id": "g1", "description": "All", "logic": "ALL", "criteria_ids": ["C1"]}
        ],
    }
    (policies_dir / "p1.json").write_text(json.dumps(policy_template), encoding="utf-8")

    policy_two = dict(policy_template, policy_id="LCD-2", title="Policy Two")
    (policies_dir / "p2.json").write_text(json.dumps(policy_two), encoding="utf-8")

    with pytest.raises(ValueError, match="mapped to multiple policies"):
        PolicyStore(data_dir=tmp_path)


async def test_fastmcp_server_registers_and_executes_all_four_tools() -> None:
    server = create_server()
    tools = await server.list_tools()
    tool_names = {tool.name for tool in tools}

    assert tool_names == {
        "lookup_icd10",
        "get_coverage_policy",
        "check_documentation_gap",
        "escalate_to_clinician",
    }

    icd_payload = _extract_mcp_payload(await server.call_tool("lookup_icd10", {"query": "G47.33"}))
    assert icd_payload["total_matches"] == 1
    assert icd_payload["matches"][0]["code"] == "G47.33"

    policy_payload = _extract_mcp_payload(
        await server.call_tool("get_coverage_policy", {"cpt_code": "E0601"})
    )
    assert policy_payload["found"] is True
    assert policy_payload["policy"]["policy_id"] == "NCD-240.4"

    gap_payload = _extract_mcp_payload(
        await server.call_tool(
            "check_documentation_gap",
            {
                "policy_id": "NCD-240.4",
                "met_criteria_ids": ["CPAP_F2F_EVAL", "CPAP_SLEEP_STUDY", "CPAP_AHI_GE_15"],
            },
        )
    )
    assert gap_payload["all_mandatory_met"] is True

    esc_payload = _extract_mcp_payload(
        await server.call_tool(
            "escalate_to_clinician",
            {
                "reason": "Ambiguous neurology exam with contradictory motor findings.",
                "missing_fields": ["clarified_motor_exam"],
            },
        )
    )
    assert esc_payload["status"] == "ESCALATE_TO_CLINICIAN"
    assert esc_payload["requires_human_review"] is True
