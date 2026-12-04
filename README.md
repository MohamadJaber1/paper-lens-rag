# Paper Lens RAG

A local web app for asking questions about scientific PDFs. Drop in a paper, ask about its methods or findings, and see the excerpts behind the answer. Select multiple papers to compare them.

## Run locally

From the project directory, copy `.env.example` to `.env` and set `GEMINI_API_KEY`. To use OpenAI, set `LLM_PROVIDER=openai` and fill in `OPENAI_API_KEY` instead.

```bash
docker compose up --build
```

Open [localhost:8000](http://localhost:8000). The first upload can take a while while the parsing and embedding models download.

To try it with public papers, run `python scripts/download_samples.py`, upload the PDFs from `samples/`, and ask “How did each paper evaluate its method?”

## How it works

![PDF indexing and question answering through OpenSearch, with scope guardrails, grounding in excerpts, and citation checks](docs/workflow.svg)

On upload, Docling parses the PDF and produces chunks with section and page information where available. FastEmbed generates the embeddings locally. OpenSearch stores the chunk text and vectors, and the original PDF stays on disk.

For a question, the app resolves follow-ups and checks whether the request is about the selected papers. On a cache miss, it plans queries, runs keyword search (BM25) and vector search, then combines their rankings with reciprocal rank fusion. Gemini or OpenAI gets the retrieved excerpts and any available publication-year metadata. The app displays the cited excerpts or reports insufficient evidence if the answer is unsupported or lacks a valid source ID.

## Where to look

| File | What it does |
| --- | --- |
| [app.py](app.py) | FastAPI endpoints for uploads, paper management, and chat |
| [parser.py](parser.py) | PDF parsing and metadata extraction |
| [search.py](search.py) | OpenSearch indexing and retrieval |
| [chat.py](chat.py) | Question routing, retrieval, and citation checks |
| [llm.py](llm.py) | Gemini and OpenAI calls |
| [static/](static/) | Browser interface |

## Tests

```bash
docker compose run --rm app pytest -m "not integration and not live" -q
docker compose run --rm -e RUN_INTEGRATION_TESTS=1 app pytest -m integration -q
```

The first command runs unit tests without LLM calls. The second checks the OpenSearch integration.

## Limits

This app is intended for local use. Keep the Compose services off public networks. Figure captions are searchable; chart images are outside the current scope. Conversation history resets when the API restarts. On a cache miss, the configured model provider receives the excerpts used to answer the question.

[MIT License](LICENSE)
