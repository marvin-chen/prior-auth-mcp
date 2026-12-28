"""Pre-flight deterministic PHI scrubber for clinical notes.

Redacts names, dates of birth, phone/fax numbers, MRNs/account IDs, SSNs,
emails, and labeled street addresses prior to outbound LLM API calls, while
preserving clinical terminology, CPT/HCPCS codes, ICD-10 codes, lab metrics,
and therapy durations so verbatim citations remain intact.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from pydantic import ConfigDict, Field

from agent.schemas import StrictModel


class PHICategory(StrEnum):
    """Supported Protected Health Information (PHI) redaction categories."""

    NAME = "NAME"
    DOB = "DOB"
    PHONE = "PHONE"
    MRN = "MRN"
    SSN = "SSN"
    EMAIL = "EMAIL"
    ADDRESS = "ADDRESS"


PLACEHOLDERS: dict[PHICategory, str] = {
    PHICategory.NAME: "[REDACTED_NAME]",
    PHICategory.DOB: "[REDACTED_DOB]",
    PHICategory.PHONE: "[REDACTED_PHONE]",
    PHICategory.MRN: "[REDACTED_MRN]",
    PHICategory.SSN: "[REDACTED_SSN]",
    PHICategory.EMAIL: "[REDACTED_EMAIL]",
    PHICategory.ADDRESS: "[REDACTED_ADDRESS]",
}

# Common clinical words that can follow "Patient:" in de-identified notes and are NOT names.
_NON_NAME_FIRST_TOKENS: frozenset[str] = frozenset(
    {
        "acute",
        "adult",
        "age",
        "assessment",
        "bilateral",
        "chief",
        "chronic",
        "complains",
        "denied",
        "denies",
        "elderly",
        "female",
        "gentleman",
        "has",
        "history",
        "is",
        "left",
        "male",
        "man",
        "mild",
        "moderate",
        "no",
        "none",
        "pediatric",
        "plan",
        "presents",
        "reports",
        "right",
        "severe",
        "states",
        "status",
        "unknown",
        "woman",
    }
)


class RedactionRecord(StrictModel):
    """Audit record for a single redaction (intentionally omits raw PHI)."""

    category: PHICategory
    placeholder: str
    span_start: int = Field(ge=0)
    span_end: int = Field(ge=0)
    original_length: int = Field(ge=1)


class ScrubResult(StrictModel):
    """Output of pre-flight PHI scrubbing."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)

    scrubbed_text: str
    redactions: list[RedactionRecord] = Field(default_factory=list)
    redaction_counts: dict[str, int] = Field(default_factory=dict)
    had_phi: bool


@dataclass(frozen=True)
class _PatternSpec:
    category: PHICategory
    priority: int
    regex: re.Pattern[str]
    target_group: int = 0
    validate_name: bool = False


@dataclass(frozen=True)
class _CandidateSpan:
    start: int
    end: int
    category: PHICategory
    priority: int


_MONTH_NAMES = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)

_NAME_TOKEN = r"[A-Z][a-zA-Z'\u2019-]{1,24}"
_MIDDLE_TOKEN = r"(?:[A-Z]\.?|[A-Z][a-zA-Z'\u2019-]{1,24})"
_HSPACE = r"[ \t]"
_PERSON_NAME = (
    rf"(?:{_NAME_TOKEN},{_HSPACE}*{_NAME_TOKEN}(?:{_HSPACE}+{_MIDDLE_TOKEN})?"
    rf"|{_NAME_TOKEN}(?:{_HSPACE}+{_MIDDLE_TOKEN}){{1,2}})"
)

_DEFAULT_PATTERNS: tuple[_PatternSpec, ...] = (
    # 1. Social Security Numbers (highest priority so they aren't confused with phones/MRNs)
    _PatternSpec(
        category=PHICategory.SSN,
        priority=10,
        regex=re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"),
    ),
    _PatternSpec(
        category=PHICategory.SSN,
        priority=11,
        regex=re.compile(r"(?i)\b(?:SSN|Social\s+Security(?:\s+Number)?)\s*[:#]?\s*(\d{9})\b"),
        target_group=1,
    ),
    # 2. Email addresses
    _PatternSpec(
        category=PHICategory.EMAIL,
        priority=20,
        regex=re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    # 3. Dates of birth (explicit DOB / Birth cues only; preserves clinical durations)
    _PatternSpec(
        category=PHICategory.DOB,
        priority=30,
        regex=re.compile(
            rf"(?i)\b(?:D\.?O\.?B\.?|Date\s+of\s+Birth|Birth\s*Date|Born(?:\s+on)?)"
            rf"\s*[:#-]?\s*"
            rf"((?:\d{{1,2}}[/-]\d{{1,2}}[/-]\d{{2,4}})|(?:\d{{4}}[/-]\d{{1,2}}[/-]\d{{1,2}})|"
            rf"(?:{_MONTH_NAMES}\s+\d{{1,2}},?\s+\d{{4}})|(?:\d{{1,2}}\s+{_MONTH_NAMES}\s+\d{{4}}))"
        ),
        target_group=1,
    ),
    # 4. MRNs, Chart Numbers, Member IDs, Account Numbers
    _PatternSpec(
        category=PHICategory.MRN,
        priority=40,
        regex=re.compile(
            r"(?i)\b(?:MRN|Medical\s+Record(?:\s+(?:Number|No\.?|#))?|"
            r"Chart\s*(?:Number|No\.?|#)|Member\s+ID|Patient\s+ID|"
            r"Account\s*(?:Number|No\.?|#))\s*[:#-]?\s*"
            r"([A-Z0-9][A-Z0-9-]{3,19})\b"
        ),
        target_group=1,
    ),
    # 5. Phone and fax numbers (US 10-digit formats; avoids 5-digit CPT codes and BP ratios)
    _PatternSpec(
        category=PHICategory.PHONE,
        priority=50,
        regex=re.compile(
            r"(?<!\d)(?:\+?1[-.\s])?(?:\(\d{3}\)[-.\s]?|\d{3}[-.\s])\d{3}[-.\s]\d{4}(?!\d)"
        ),
    ),
    # 6. Labeled street addresses
    _PatternSpec(
        category=PHICategory.ADDRESS,
        priority=60,
        regex=re.compile(r"(?i)\b(?:Home\s+|Street\s+|Mailing\s+)?Address\s*:\s*([^\n;]+)"),
        target_group=1,
    ),
    # 7. Labeled patient / provider names
    _PatternSpec(
        category=PHICategory.NAME,
        priority=70,
        regex=re.compile(
            rf"\b(?:Patient\s+Name|Patient|Full\s+Name|Name|Attending(?:\s+Physician)?|"
            rf"Referring(?:\s+Physician|\s+Provider)?|Signed\s+by|Provider)\s*:{_HSPACE}*"
            rf"(?:(?:Dr|Mr|Mrs|Ms|Miss)\.?{_HSPACE}+)?({_PERSON_NAME})"
        ),
        target_group=1,
        validate_name=True,
    ),
    # 8. Honorific-prefixed names anywhere in free text (Mr./Mrs./Ms./Miss/Dr.)
    _PatternSpec(
        category=PHICategory.NAME,
        priority=75,
        regex=re.compile(rf"\b(?:Mr|Mrs|Ms|Miss|Dr)\.?{_HSPACE}+({_PERSON_NAME})"),
        target_group=0,
        validate_name=True,
    ),
)


class PHIScrubber:
    """Deterministic regex-based PHI scrubber with non-overlapping span resolution."""

    def __init__(self, patterns: tuple[_PatternSpec, ...] = _DEFAULT_PATTERNS) -> None:
        self._patterns = patterns

    def scrub(self, text: str) -> ScrubResult:
        """Scrub PHI from `text` and return scrubbed text plus non-sensitive audit metadata."""
        candidates: list[_CandidateSpan] = []

        for spec in self._patterns:
            for match in spec.regex.finditer(text):
                start, end = match.span(spec.target_group)
                if start < 0 or end <= start:
                    continue
                if spec.validate_name and not self._looks_like_person_name(
                    match.group(spec.target_group)
                ):
                    continue
                candidates.append(
                    _CandidateSpan(
                        start=start,
                        end=end,
                        category=spec.category,
                        priority=spec.priority,
                    )
                )

        selected = self._resolve_overlaps(candidates)

        parts: list[str] = []
        redactions: list[RedactionRecord] = []
        counts: dict[str, int] = {}
        cursor = 0

        for span in selected:
            parts.append(text[cursor : span.start])
            placeholder = PLACEHOLDERS[span.category]
            parts.append(placeholder)
            cursor = span.end

            redactions.append(
                RedactionRecord(
                    category=span.category,
                    placeholder=placeholder,
                    span_start=span.start,
                    span_end=span.end,
                    original_length=span.end - span.start,
                )
            )
            key = span.category.value
            counts[key] = counts.get(key, 0) + 1

        parts.append(text[cursor:])
        scrubbed_text = "".join(parts)

        return ScrubResult(
            scrubbed_text=scrubbed_text,
            redactions=redactions,
            redaction_counts=counts,
            had_phi=len(redactions) > 0,
        )

    @staticmethod
    def _looks_like_person_name(candidate: str) -> bool:
        cleaned = re.sub(r"^(?:Mr|Mrs|Ms|Miss|Dr)\.?\s+", "", candidate.strip())
        first_token = re.split(r"[\s,]+", cleaned, maxsplit=1)[0].lower()
        return bool(first_token) and first_token not in _NON_NAME_FIRST_TOKENS

    @staticmethod
    def _resolve_overlaps(candidates: list[_CandidateSpan]) -> list[_CandidateSpan]:
        """Select non-overlapping spans, preferring higher priority and then longer spans."""
        ordered = sorted(
            candidates,
            key=lambda s: (s.priority, -(s.end - s.start), s.start),
        )
        accepted: list[_CandidateSpan] = []
        for candidate in ordered:
            overlaps = any(
                not (candidate.end <= existing.start or candidate.start >= existing.end)
                for existing in accepted
            )
            if not overlaps:
                accepted.append(candidate)
        return sorted(accepted, key=lambda s: s.start)


_DEFAULT_SCRUBBER = PHIScrubber()


def scrub_phi(text: str) -> ScrubResult:
    """Module-level convenience function using the default `PHIScrubber`."""
    return _DEFAULT_SCRUBBER.scrub(text)
