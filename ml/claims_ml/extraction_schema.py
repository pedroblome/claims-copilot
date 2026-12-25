"""What we extract from a CMS-1500, and how a prediction is compared with the ground truth.

Extractors copy values as printed. `normalize` then turns them into one canonical form, so the
regex and the LLM are judged on the value they read, not on how they formatted it.
"""

from __future__ import annotations

import re
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

MISSING = ""  # an extractor returns "" when it cannot read a field: better than a guess


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Diagnosis(_Strict):
    code: str = Field(description="Box 21 code, digits only (SNOMED CT in this project)")
    description: str = Field(description="Text printed next to the code")


class ServiceLine(_Strict):
    service_date: str = Field(description="Box 24A, as printed")
    procedure_code: str = Field(description="Box 24D code")
    diagnosis_pointer: str = Field(description="Box 24E letters, e.g. AB")
    charge: str = Field(description="Box 24F")
    units: str = Field(description="Box 24G")


class ClaimForm(_Strict):
    insured_id: str = Field(description="Box 1a")
    patient_name: str = Field(description="Box 2, LAST, FIRST")
    patient_birth_date: str = Field(description="Box 3, as printed")
    patient_sex: str = Field(description="Box 3, the marked option: M or F")
    insured_name: str = Field(description="Box 4, LAST, FIRST")
    patient_address: str = Field(description="Box 5, street line only")
    patient_city: str = Field(description="Box 5")
    patient_state: str = Field(description="Box 5, two letters")
    patient_zip: str = Field(description="Box 5, five digits")
    diagnoses: list[Diagnosis] = Field(description="Box 21, one item per printed line")
    service_lines: list[ServiceLine] = Field(description="Box 24, one item per printed line")
    patient_account: str = Field(description="Box 26")
    total_charge: str = Field(description="Box 28")
    amount_paid: str = Field(description="Box 29")
    provider_name: str = Field(description="Box 33")
    provider_npi: str = Field(description="Box 33a")


DATES = {"patient_birth_date", "service_date"}
MONEY = {"charge", "total_charge", "amount_paid"}
DIGITS = {"patient_zip", "provider_npi", "code", "procedure_code", "units"}


def normalize(field: str, value: str) -> str:
    v = " ".join(value.upper().split())
    if not v:
        return MISSING
    if field in DATES:
        digits = re.sub(r"\D", "", v)
        for fmt, size in (("%m%d%Y", 8), ("%m%d%y", 6)):
            if len(digits) == size:
                try:
                    return datetime.strptime(digits, fmt).date().isoformat()
                except ValueError:
                    break
        return v
    if field in MONEY:
        try:
            return f"{float(re.sub(r'[$, ]', '', v)):.2f}"
        except ValueError:
            return v
    if field in DIGITS:
        return v.replace(" ", "")
    # Free text: punctuation and spacing are not what we are measuring.
    return " ".join(re.sub(r"[^A-Z0-9]+", " ", v).split())


def leaves(form: ClaimForm) -> dict[str, str]:
    """Flatten to {path: normalized value}, e.g. service_lines[0].charge -> 120.00."""
    out = {}
    for name, value in form.model_dump().items():
        if isinstance(value, list):
            for i, item in enumerate(value):
                out |= {f"{name}[{i}].{k}": normalize(k, v) for k, v in item.items()}
        else:
            out[name] = normalize(name, value)
    return out


def field_type(path: str) -> str:
    return re.sub(r"\[\d+\]", "", path)


def compare(gold: ClaimForm, pred: ClaimForm) -> dict[str, str]:
    """Label every field: correct, missing (left blank), wrong, or invented (not on the form)."""
    g, p = leaves(gold), leaves(pred)
    out = {}
    for path, value in g.items():
        got = p.get(path, MISSING)
        out[path] = "correct" if got == value else "missing" if got == MISSING else "wrong"
    out |= {path: "invented" for path, v in p.items() if path not in g and v != MISSING}
    return out
