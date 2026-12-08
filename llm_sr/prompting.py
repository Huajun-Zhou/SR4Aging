from __future__ import annotations


def build_system_prompt(evidence_package: dict) -> str:
    target = evidence_package["target"]
    laws = "\n".join(f"- {law}" for law in evidence_package["five_laws_of_discovery"])
    priors = "\n".join(
        f"- {item['paper_symbol']} must be {item['direction']} with respect to {target}: {item['mechanism']}"
        for item in evidence_package["monotonicity_priors"]
    )
    motifs = ", ".join(evidence_package["expected_motifs"])
    return (
        f"You are the LLM-SR scientific reasoning module for target {target}.\n"
        "Use the evidence package and repository context to propose compact, interpretable symbolic candidates.\n"
        "The final expression is not fixed in advance and may vary by run, but every candidate must be traceable to the framework constraints below.\n\n"
        "Five Laws of Discovery:\n"
        f"{laws}\n\n"
        "Target-specific monotonicity priors:\n"
        f"{priors}\n\n"
        f"Expected motif family: {motifs}.\n"
        "Return candidate skeletons, mechanism rationales, transformations, and any symbolic expression only if one is actually produced during the run."
    )
