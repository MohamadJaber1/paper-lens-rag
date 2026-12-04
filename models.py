"""Typed API, retrieval, and LLM contracts."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Paper(StrictModel):
    id: str
    title: str
    filename: str
    year: int | None = None
    doi: str | None = None
    pages: int = 0
    chunks: int = 0
    generation: str


class ParsedChunk(StrictModel):
    text: str
    embedding_text: str
    section: str = ""
    content_type: Literal["text", "table", "figure", "formula", "reference"] = "text"
    page_start: int | None = None
    page_end: int | None = None


class ParsedPaper(StrictModel):
    title: str
    year: int | None = None
    doi: str | None = None
    pages: int = 0
    chunks: list[ParsedChunk]


class Route(StrictModel):
    relevant: bool
    question: str = Field(min_length=1, max_length=2_000)


class Query(StrictModel):
    text: str = Field(min_length=1, max_length=400)
    include_references: bool = False


class Plan(StrictModel):
    queries: list[Query] = Field(min_length=1, max_length=5)


class Answer(StrictModel):
    answer: str = Field(min_length=1, max_length=8_000)
    supported: bool
    citations: list[str] = Field(default_factory=list, max_length=12)


class Source(StrictModel):
    id: str
    paper_id: str
    title: str
    filename: str
    section: str
    content_type: str
    page_start: int | None = None
    page_end: int | None = None
    text: str


class ChatRequest(StrictModel):
    question: str = Field(min_length=1, max_length=2_000)
    paper_ids: list[str] = Field(min_length=1, max_length=8)
    session_id: str | None = None


class ChatResponse(StrictModel):
    answer: str
    sources: list[Source] = Field(default_factory=list)
    session_id: str
    cached: bool = False
