
import re


def extract_citations(text: str) -> list[str]:
    return list(dict.fromkeys(
        re.findall(r"\[D\d+\]", text)
    ))


def validate_evidence(findings: list[dict]) -> dict:

    successful = [
        item for item in findings
        if item.get("success")
    ]

    evidence = "\n".join(
        item["result"] for item in successful
    )

    citations = extract_citations(evidence)

    return {
        "grounded": bool(successful),
        "citations": citations,
        "evidence": evidence,
    }


def validate_answer(answer: str, evidence: str) -> dict:

    citations = extract_citations(answer)
    evidence_citations = extract_citations(evidence)

    valid = [
        citation for citation in citations
        if citation in evidence_citations
    ]

    invalid = [
        citation for citation in citations
        if citation not in evidence_citations
    ]

    return {
        "valid": not invalid,
        "citations": valid,
        "invalid_citations": invalid,
    }
