"""Run the human-review evaluation set against papers already selected in the index."""
import argparse
import json
from pathlib import Path

from chat import answer_question
from models import ChatRequest
from search import client, list_papers


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paper_ids", nargs="+", help="IDs printed by manage_papers.py list")
    args = parser.parse_args()
    questions = json.loads(Path("evaluation_questions.json").read_text(encoding="utf-8"))
    db = client()
    selected = [paper for paper in list_papers(db) if paper.id in args.paper_ids]
    if len(selected) != len(set(args.paper_ids)):
        raise SystemExit("One or more paper IDs are not indexed.")
    for item in questions:
        result = answer_question(db, ChatRequest(question=item["question"], paper_ids=args.paper_ids), selected)
        print(json.dumps({
            "question": item["question"],
            "answer": result.answer,
            "sources": [source.id for source in result.sources],
            "review_checks": item["checks"],
        }, indent=2))


if __name__ == "__main__":
    main()
