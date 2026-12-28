"""Unit tests for pre-flight PHI scrubbing and clinical-content preservation."""

from __future__ import annotations

from agent.phi_scrubber import PHICategory, scrub_phi


def test_scrubs_labeled_and_inline_phi_categories() -> None:
    raw_note = (
        "Patient Name: Jane M. Doe\n"
        "DOB: 04/12/1968\n"
        "MRN: A-9823741\n"
        "SSN: 123-45-6789\n"
        "Phone: (617) 555-0192 | Email: jane.doe@example.org\n"
        "Address: 42 Beacon Street, Apt 3B, Boston, MA 02108\n"
        "History: Mrs. Jane Doe presents with 8 weeks of lumbar radiculopathy (M54.16).\n"
        "Attending Physician: Dr. Sarah Chen\n"
    )

    result = scrub_phi(raw_note)

    assert result.had_phi is True
    for leaked in (
        "Jane M. Doe",
        "Jane Doe",
        "04/12/1968",
        "A-9823741",
        "123-45-6789",
        "(617) 555-0192",
        "jane.doe@example.org",
        "42 Beacon Street",
        "Sarah Chen",
    ):
        assert leaked not in result.scrubbed_text

    assert "[REDACTED_NAME]" in result.scrubbed_text
    assert "[REDACTED_DOB]" in result.scrubbed_text
    assert "[REDACTED_MRN]" in result.scrubbed_text
    assert "[REDACTED_SSN]" in result.scrubbed_text
    assert "[REDACTED_PHONE]" in result.scrubbed_text
    assert "[REDACTED_EMAIL]" in result.scrubbed_text
    assert "[REDACTED_ADDRESS]" in result.scrubbed_text

    assert result.redaction_counts[PHICategory.DOB.value] == 1
    assert result.redaction_counts[PHICategory.MRN.value] == 1
    assert result.redaction_counts[PHICategory.SSN.value] == 1
    assert result.redaction_counts[PHICategory.PHONE.value] == 1
    assert result.redaction_counts[PHICategory.EMAIL.value] == 1
    assert result.redaction_counts[PHICategory.ADDRESS.value] == 1
    assert result.redaction_counts[PHICategory.NAME.value] >= 3


def test_preserves_clinical_codes_durations_metrics_and_deidentified_notes() -> None:
    clean_note = (
        "Patient: 62-year-old male presenting for CPAP prior authorization (HCPCS E0601).\n"
        "Diagnosis: Obstructive sleep apnea (ICD-10 G47.33) and hypertension (I10).\n"
        "Vitals: BP 132/84, HR 72. Sleep study shows AHI 22.4 events/hour.\n"
        "Also completed 6 weeks of physical therapy for lumbar pain (CPT 72148, M54.50).\n"
    )

    result = scrub_phi(clean_note)

    assert result.had_phi is False
    assert result.scrubbed_text == clean_note
    assert result.redactions == []
    assert result.redaction_counts == {}


def test_scrubs_written_dob_and_comma_formatted_names() -> None:
    note = (
        "Patient Name: Smith, Robert\n"
        "Date of Birth: March 9, 1971\n"
        "Medical Record Number: 00451234\n"
        "Callback: +1-415-555-0144\n"
    )
    result = scrub_phi(note)

    assert "Smith, Robert" not in result.scrubbed_text
    assert "March 9, 1971" not in result.scrubbed_text
    assert "00451234" not in result.scrubbed_text
    assert "415-555-0144" not in result.scrubbed_text
    assert result.scrubbed_text.startswith("Patient Name: [REDACTED_NAME]\n")


def test_scrubbing_is_idempotent_and_audit_records_omit_raw_phi() -> None:
    raw_note = "Patient: Alice Walker. DOB: 1980-07-22. MRN: 99112233. Phone: 212-555-0188."
    first = scrub_phi(raw_note)
    second = scrub_phi(first.scrubbed_text)

    assert first.had_phi is True
    assert second.had_phi is False
    assert second.scrubbed_text == first.scrubbed_text

    serialized_audit = first.model_dump_json(exclude={"scrubbed_text"})
    for raw_phi in ("Alice Walker", "1980-07-22", "99112233", "212-555-0188"):
        assert raw_phi not in serialized_audit
