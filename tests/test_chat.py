from unittest.mock import Mock

import chat
from models import Answer, ChatRequest, Paper, Plan, Query, Route


PAPER = Paper(
    id="a" * 64,
    title="A Paper",
    filename="paper.pdf",
    pages=2,
    chunks=1,
    generation="g1",
)


def test_grounded_answer_exposes_only_valid_citations(monkeypatch):
    outputs = iter([
        Route(relevant=True, question="What is the result?"),
        Plan(queries=[Query(text="result")]),
        Answer(answer="Accuracy improved.", supported=True, citations=["S1", "S99"]),
    ])
    monkeypatch.setattr(chat, "complete", lambda *args: next(outputs))
    monkeypatch.setattr(chat, "get_cached", lambda *args: None)
    monkeypatch.setattr(chat, "set_cached", Mock())
    monkeypatch.setattr(chat, "retrieve", lambda *args: [{
        "id": "chunk", "paper_id": PAPER.id, "title": PAPER.title,
        "filename": PAPER.filename, "section": "Results", "content_type": "text",
        "page_start": 2, "page_end": 2, "text": "Accuracy improved by 4 points.",
    }])

    response = chat.answer_question(Mock(), ChatRequest(
        question="What is the result?", paper_ids=[PAPER.id]
    ), [PAPER])

    assert response.answer == "Accuracy improved."
    assert [source.id for source in response.sources] == ["S1"]


def test_unrelated_request_stops_before_retrieval(monkeypatch):
    monkeypatch.setattr(chat, "complete", lambda *args: Route(relevant=False, question="stock price"))
    retrieve = Mock()
    monkeypatch.setattr(chat, "retrieve", retrieve)

    response = chat.answer_question(Mock(), ChatRequest(
        question="Tell me a stock price", paper_ids=[PAPER.id]
    ), [PAPER])

    assert "selected scientific papers" in response.answer
    retrieve.assert_not_called()


def test_unsupported_answer_returns_no_sources(monkeypatch):
    outputs = iter([
        Route(relevant=True, question="Unknown fact?"),
        Plan(queries=[Query(text="unknown fact")]),
        Answer(answer="I guess 42.", supported=False, citations=[]),
    ])
    monkeypatch.setattr(chat, "complete", lambda *args: next(outputs))
    monkeypatch.setattr(chat, "get_cached", lambda *args: None)
    monkeypatch.setattr(chat, "retrieve", lambda *args: [{
        "id": "chunk", "paper_id": PAPER.id, "title": PAPER.title,
        "filename": PAPER.filename, "section": "Methods", "content_type": "text",
        "page_start": 1, "page_end": 1, "text": "Unrelated evidence.",
    }])

    response = chat.answer_question(Mock(), ChatRequest(
        question="Unknown fact?", paper_ids=[PAPER.id]
    ), [PAPER])

    assert "not contain enough evidence" in response.answer
    assert response.sources == []


def test_multi_paper_retrieval_is_interleaved(monkeypatch):
    monkeypatch.setattr(chat, "retrieve", lambda _db, paper_ids, _queries: [
        {"id": f"{paper_ids[0]}-1"}, {"id": f"{paper_ids[0]}-2"}
    ])

    rows = chat._balanced_retrieve(Mock(), ["paper-a", "paper-b"], [Query(text="compare")])

    assert [row["id"] for row in rows] == [
        "paper-a-1", "paper-b-1", "paper-a-2", "paper-b-2"
    ]
