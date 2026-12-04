"""FastAPI entry point for paper CRUD and grounded chat."""
import re
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from chat import answer_question
from config import CHUNK_INDEX, MAX_PDF_BYTES, ROOT, UPLOAD_DIR
from llm import ProviderError
from models import ChatRequest, ChatResponse, Paper
from parser import parse_pdf
from response_cache import create_cache_index
from search import client, create_index, delete_paper, index_paper, list_papers, paper_id

SHA256 = re.compile(r"^[a-f0-9]{64}$")


@asynccontextmanager
async def lifespan(_: FastAPI):
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    db = client()
    create_index(db)
    create_cache_index(db)
    yield


app = FastAPI(title="Scientific Paper RAG", version="1.0.0", lifespan=lifespan)


@app.get("/api/health")
def health() -> dict:
    db = client()
    return {"status": "ok", "opensearch": db.cluster.health()["status"]}


@app.get("/api/papers", response_model=list[Paper])
def papers() -> list[Paper]:
    return list_papers(client())


@app.post("/api/papers", response_model=Paper, status_code=201)
async def upload_paper(file: UploadFile = File(...)) -> Paper:
    filename = Path(file.filename or "paper.pdf").name
    if Path(filename).suffix.casefold() != ".pdf":
        raise HTTPException(400, "Only PDF files are accepted.")
    content = await file.read(MAX_PDF_BYTES + 1)
    if len(content) > MAX_PDF_BYTES:
        raise HTTPException(413, "PDF exceeds the 30 MB upload limit.")
    if not content.startswith(b"%PDF-"):
        raise HTTPException(400, "The uploaded file is not a valid PDF.")

    pid = paper_id(content)
    destination = UPLOAD_DIR / f"{pid}.pdf"
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", dir=UPLOAD_DIR, delete=False) as temporary:
            temporary.write(content)
            temporary_path = Path(temporary.name)
        parsed = parse_pdf(temporary_path)
        paper = index_paper(client(), pid, filename, parsed)
        temporary_path.replace(destination)
        return paper
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        if "temporary_path" in locals():
            temporary_path.unlink(missing_ok=True)


@app.delete("/api/papers/{pid}")
def remove_paper(pid: str) -> dict:
    if not SHA256.fullmatch(pid):
        raise HTTPException(400, "Invalid paper ID.")
    deleted = delete_paper(client(), pid)
    (UPLOAD_DIR / f"{pid}.pdf").unlink(missing_ok=True)
    if not deleted:
        raise HTTPException(404, "Paper not found.")
    return {"deleted_chunks": deleted}


@app.get("/api/papers/{pid}/file", response_class=FileResponse)
def paper_file(pid: str):
    if not SHA256.fullmatch(pid):
        raise HTTPException(400, "Invalid paper ID.")
    path = UPLOAD_DIR / f"{pid}.pdf"
    if not path.exists():
        raise HTTPException(404, "PDF not found.")
    return FileResponse(path, media_type="application/pdf")


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    available = {paper.id: paper for paper in list_papers(client())}
    if unknown := set(request.paper_ids) - available.keys():
        raise HTTPException(404, f"Unknown paper IDs: {', '.join(sorted(unknown))}")
    selected = [available[pid] for pid in request.paper_ids]
    try:
        return answer_question(client(), request, selected)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    except ProviderError as exc:
        raise HTTPException(502, str(exc)) from exc


@app.get("/api/index")
def index_info() -> dict:
    return {"index": CHUNK_INDEX, "documents": client().count(index=CHUNK_INDEX)["count"]}


app.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="static")
