"""Download two public arXiv papers for a local demo. PDFs remain git-ignored."""
import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"


def main() -> None:
    papers = json.loads((ROOT / "sample_papers.json").read_text(encoding="utf-8"))
    SAMPLES.mkdir(exist_ok=True)
    for paper in papers:
        destination = SAMPLES / paper["filename"]
        if destination.exists():
            print(f"Already present: {destination.name}")
            continue
        request = Request(paper["pdf_url"], headers={"User-Agent": "paper-lens-demo/1.0"})
        with urlopen(request, timeout=60) as response:
            destination.write_bytes(response.read())
        print(f"Downloaded: {paper['title']} -> {destination}")


if __name__ == "__main__":
    main()
