"""Small command-line interface for the same CRUD operations as the browser."""
import argparse
import json
import shutil
from pathlib import Path

from config import UPLOAD_DIR
from parser import parse_pdf
from search import client, delete_paper, index_paper, list_papers, paper_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    upload = commands.add_parser("upload")
    upload.add_argument("pdf", type=Path)
    remove = commands.add_parser("remove")
    remove.add_argument("paper_id")
    args = parser.parse_args()
    db = client()

    if args.command == "list":
        print(json.dumps([paper.model_dump() for paper in list_papers(db)], indent=2))
    elif args.command == "upload":
        content = args.pdf.read_bytes()
        if not content.startswith(b"%PDF-"):
            raise SystemExit("Not a PDF file.")
        pid = paper_id(content)
        paper = index_paper(db, pid, args.pdf.name, parse_pdf(args.pdf))
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.pdf, UPLOAD_DIR / f"{pid}.pdf")
        print(paper.model_dump_json(indent=2))
    else:
        deleted = delete_paper(db, args.paper_id)
        (UPLOAD_DIR / f"{args.paper_id}.pdf").unlink(missing_ok=True)
        print(json.dumps({"deleted_chunks": deleted}))


if __name__ == "__main__":
    main()
