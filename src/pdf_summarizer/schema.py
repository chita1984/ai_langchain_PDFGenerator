"""The structured summary contract.

Summaries are validated Pydantic models rather than free-form text, so the UI
can render predictable sections and the CLI can emit stable JSON.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class KeyTerm(BaseModel):
    """A domain-specific term worth explaining to a reader."""

    term: str = Field(description="The term exactly as it appears in the document.")
    definition: str = Field(description="A one-sentence explanation in plain language.")


class Summary(BaseModel):
    """A summarised document."""

    title: str = Field(description="A short, descriptive title for the document.")
    document_type: str = Field(
        default="unknown",
        description="What kind of document it is, e.g. research paper, contract, report.",
    )
    executive_summary: str = Field(
        description="Two to four paragraphs capturing the document's purpose and findings."
    )
    key_points: list[str] = Field(
        default_factory=list,
        description="The most important claims or findings, one per entry.",
    )
    key_terms: list[KeyTerm] = Field(
        default_factory=list,
        description="Notable terms a non-expert would need defined.",
    )
    action_items: list[str] = Field(
        default_factory=list,
        description="Concrete next steps or obligations the document implies.",
    )
    limitations: list[str] = Field(
        default_factory=list,
        description="Caveats, missing information, or reasons the summary may be incomplete.",
    )
    degraded: bool = Field(
        default=False,
        description="True when the model could not produce a fully structured summary.",
    )

    def to_markdown(self) -> str:
        """Render the summary as Markdown for display or download."""
        lines = [f"# {self.title}", ""]

        if self.document_type and self.document_type != "unknown":
            lines += [f"*Document type: {self.document_type}*", ""]

        if self.degraded:
            lines += [
                "> **Note:** this summary was produced without full structured",
                "> output, so some sections may be missing.",
                "",
            ]

        lines += ["## Executive summary", "", self.executive_summary.strip(), ""]

        if self.key_points:
            lines += ["## Key points", ""]
            lines += [f"- {point.strip()}" for point in self.key_points if point.strip()]
            lines.append("")

        if self.key_terms:
            lines += ["## Key terms", ""]
            for entry in self.key_terms:
                lines.append(f"- **{entry.term}** - {entry.definition}")
            lines.append("")

        if self.action_items:
            lines += ["## Action items", ""]
            lines += [f"- {item.strip()}" for item in self.action_items if item.strip()]
            lines.append("")

        if self.limitations:
            lines += ["## Limitations", ""]
            lines += [f"- {note.strip()}" for note in self.limitations if note.strip()]
            lines.append("")

        return "\n".join(lines).rstrip() + "\n"


__all__ = ["KeyTerm", "Summary"]
