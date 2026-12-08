from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class RunConfig:
    target: str
    fold: int
    dataset_root: Path
    output_root: Path
    provider: str = "template"
    model: str = "qwen3-max"
    api_base: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    api_key_env: str = "DASHSCOPE_API_KEY"
    seed: int = 0
    candidate_count: int = 8
    llm_retries: int = 3
    refinement_rounds: int = 1
    manual_candidates: Path | None = None

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["dataset_root"] = str(self.dataset_root)
        payload["output_root"] = str(self.output_root)
        payload["manual_candidates"] = None if self.manual_candidates is None else str(self.manual_candidates)
        return payload


@dataclass
class CandidateRecord:
    candidate_id: str
    target: str
    fold: int
    skeleton: str
    rationale: str
    mechanisms: list[str]
    transforms: list[str]
    expression: str | None = None
    parameters: dict[str, float] = field(default_factory=dict)
    source: str = "template"

    def to_dict(self) -> dict:
        return asdict(self)
