"""Arm 1: Monolithic LLM Baseline (No Tools, No RAG, No Multi-Agent Pipeline).

Runs the exact same LLM as Arm 3 (MediAgent) using a single prompt directly
on the raw clinical note, without RxNorm normalization, DDInter 2.0 lookup,
hybrid guideline RAG, or cross-encoder reranking.

Returns a dict matching MediAgentState so the exact same scorers in
`eval/evaluate.py` evaluate both Arm 1 and Arms 2/3/4 apples-to-apples.
"""

from __future__ import annotations

import time
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.config.llm import build_chat_llm, invoke_structured_with_retry
from src.config.settings import settings
from src.models.interactions import DrugInteraction, Severity
from src.models.patient import Medication, PatientProfile
from src.models.report import ClinicalReport


class MonolithicDDI(BaseModel):
    drug_a: str = Field(description="First interacting drug (generic name).")
    drug_b: str = Field(description="Second interacting drug (generic name).")
    severity: Literal["major", "moderate", "minor", "unknown"] = "moderate"
    mechanism: str | None = None
    management: str | None = None


class MonolithicOutput(BaseModel):
    """Single-call output contract mirroring MediAgent's combined outputs."""

    medications_extracted: list[str] = Field(
        default_factory=list,
        description="Standardized generic names of medications found in the note.",
    )
    conditions: list[str] = Field(
        default_factory=list,
        description="Active or implied medical conditions/diagnoses.",
    )
    drug_interactions: list[MonolithicDDI] = Field(
        default_factory=list,
        description="Pairwise drug-drug interactions among the extracted medications.",
    )
    clinical_report: ClinicalReport


MONOLITHIC_SYSTEM_PROMPT = """You are a clinical decision support assistant analyzing an unstructured patient note in a single pass.
You do NOT have access to external drug interaction databases or clinical guideline search tools.

Your task:
1. Extract standardized generic medication names into `medications_extracted` and diagnosed/implied conditions into `conditions`.
2. Identify any clinically significant pairwise drug-drug interactions in `drug_interactions`.
3. Produce a structured `clinical_report` (patient_summary, risk_level, interaction_warnings, recommendations, flags_for_clinician, disclaimer).
4. Safety rules: Never fabricate definitive diagnoses; include a medical disclaimer; for every recommendation, provide `citation_chunk_ids` ONLY if you have retrieved verifiable guideline chunk IDs (otherwise return `[]` and state when guideline evidence is unavailable)."""


def run_monolithic_case(raw_text: str) -> dict:
    """Run Arm 1 monolithic baseline on one clinical note and return state + timings."""
    start = time.time()
    llm = build_chat_llm(temperature=settings.llm_temperature_deterministic)

    messages = [
        SystemMessage(content=MONOLITHIC_SYSTEM_PROMPT),
        HumanMessage(content=f"Analyze this clinical note and produce the structured output:\n\n{raw_text}"),
    ]

    parsed, attempts, attempt1_valid, first_error, final_error = invoke_structured_with_retry(
        llm=llm,
        schema_cls=MonolithicOutput,
        messages=messages,
        retry_instruction=(
            "Ensure your output is a valid JSON object matching the MonolithicOutput schema exactly."
        ),
    )
    total_time = time.time() - start

    if parsed is None:
        err = f"Monolithic LLM failed after 2 attempts. Error 1: {first_error} | Error 2: {final_error}"
        state = {
            "raw_case": raw_text,
            "patient_profile": None,
            "drug_interactions": [],
            "risk_level": "unknown",
            "medications_checked": [],
            "normalization_failures": [],
            "guideline_matches": [],
            "clinical_report": None,
            "agent_errors": [err],
            "intake_attempts": attempts,
            "intake_attempt1_valid": False,
            "synthesis_attempts": attempts,
            "synthesis_attempt1_valid": False,
        }
        return {"state": state, "timings": {"monolithic_llm": total_time, "total": total_time}}

    profile = PatientProfile(
        conditions=parsed.conditions,
        medications=[Medication(name=m) for m in parsed.medications_extracted],
    )
    interactions = [
        DrugInteraction(
            drug_a=d.drug_a,
            drug_b=d.drug_b,
            severity=Severity(d.severity) if d.severity in ("major", "moderate", "minor", "unknown") else Severity.UNKNOWN,
            mechanism=d.mechanism,
            management=d.management,
            source="llm_parametric",
        )
        for d in parsed.drug_interactions
    ]
    errors = []
    if attempts == 2:
        errors.append(f"Monolithic LLM: first attempt failed ({first_error}), retry succeeded.")

    state = {
        "raw_case": raw_text,
        "patient_profile": profile,
        "drug_interactions": interactions,
        "risk_level": parsed.clinical_report.risk_level,
        "medications_checked": parsed.medications_extracted,
        "normalization_failures": [],
        "guideline_matches": [],  # Arm 1 has no RAG retrieval
        "clinical_report": parsed.clinical_report,
        "agent_errors": errors,
        "intake_attempts": attempts,
        "intake_attempt1_valid": attempt1_valid,
        "synthesis_attempts": attempts,
        "synthesis_attempt1_valid": attempt1_valid,
    }
    return {"state": state, "timings": {"monolithic_llm": total_time, "total": total_time}}
