"""Print retrieval provenance for a quick local smoke test."""
import argparse

from models import Query
from search import client, retrieve


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paper_id")
    parser.add_argument("question")
    args = parser.parse_args()
    rows = retrieve(client(), [args.paper_id], [Query(text=args.question)])
    for row in rows:
        print({
            "title": row["title"],
            "section": row.get("section"),
            "page": row.get("page_start"),
            "content_type": row.get("content_type"),
        })


if __name__ == "__main__":
    main()
