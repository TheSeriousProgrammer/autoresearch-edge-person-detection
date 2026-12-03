"""Experiment context describes provenance; it never changes benchmark scoring."""

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SubmissionMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    description: str = Field(min_length=1, max_length=4000)
    changes: str = Field(min_length=1, max_length=4000)
    hypothesis: str = Field(min_length=1, max_length=2000)
    parent_submission_ids: list[str] = Field(default_factory=list, max_length=5)
    local_evidence: str | None = Field(default=None, max_length=4000)

    @field_validator("parent_submission_ids")
    @classmethod
    def validate_parents(cls, parents: list[str]) -> list[str]:
        import re

        if len(set(parents)) != len(parents):
            raise ValueError("Parent submission IDs must be unique")
        if any(not re.fullmatch(r"[0-9a-f]{32}", parent) for parent in parents):
            raise ValueError("Invalid parent submission ID")
        return parents
