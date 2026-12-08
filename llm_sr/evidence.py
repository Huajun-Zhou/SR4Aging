from __future__ import annotations

from .data import FEATURE_COLUMNS, PAPER_SYMBOLS


FIVE_LAWS = [
    "physical_monotonicity",
    "mechanism_driven_transformations",
    "structural_decomposition",
    "occams_razor",
    "scaling_and_bias_calibration",
]

TARGET_PRIORS = {
    "Fe": [
        {
            "feature": "XLD",
            "paper_symbol": "XLD",
            "direction": "decreasing",
            "mechanism": "tighter polymer networks reduce chain extensibility",
        },
        {
            "feature": "LC_plasticizer",
            "paper_symbol": "LCp",
            "direction": "increasing",
            "mechanism": "plasticizer facilitates chain sliding and extension",
        },
    ],
    "Hardness": [
        {
            "feature": "XLD",
            "paper_symbol": "XLD",
            "direction": "increasing",
            "mechanism": "network stiffening increases resistance to indentation",
        },
        {
            "feature": "LC_plasticizer",
            "paper_symbol": "LCp",
            "direction": "decreasing",
            "mechanism": "plasticizer increases free volume and softens the matrix",
        },
        {
            "feature": "v3",
            "paper_symbol": "nu3",
            "direction": "decreasing",
            "mechanism": "double-bond depletion tracks progress toward a harder aged state",
        },
    ],
}

TARGET_MOTIFS = {
    "Fe": ["inv(XLD)", "linear(w2)", "nonlinear(w4)"],
    "Hardness": ["linear(XLD)", "inv(v3)", "quadratic(w4)"],
}


def build_evidence_package(target: str, feature_ranges: dict, split_summary: dict) -> dict:
    return {
        "target": target,
        "feature_space": [
            {
                "raw_name": feature,
                "paper_symbol": PAPER_SYMBOLS[feature],
                "range": feature_ranges[feature],
            }
            for feature in FEATURE_COLUMNS
        ],
        "five_laws_of_discovery": FIVE_LAWS,
        "monotonicity_priors": TARGET_PRIORS[target],
        "expected_motifs": TARGET_MOTIFS[target],
        "split_protocol": split_summary,
        "notes": {
            "constraint_style": "soft priors with diagnostic checks rather than hard symbolic filtering",
            "framework_scope": "repository scaffold for evidence, prompting, candidate bookkeeping, diagnostics, and selection",
        },
    }
