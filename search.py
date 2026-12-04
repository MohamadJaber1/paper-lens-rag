"""Paper storage and transparent BM25 + vector retrieval."""
import hashlib
from functools import lru_cache
from pathlib import Path

from opensearchpy import OpenSearch, helpers

from config import (
    CHUNKER_VERSION,
    CHUNK_INDEX,
    EMBED_DIMENSION,
    EMBED_MODEL,
    FASTEMBED_CACHE_PATH,
    INDEX_REPLICAS,
    INDEX_SHARDS,
    LEXICAL_CANDIDATES,
    OPENSEARCH_TIMEOUT,
    OPENSEARCH_URL,
    RESULTS_PER_QUERY,
    RRF_K,
    VECTOR_CANDIDATES,
)
from models import Paper, ParsedPaper, Query


def client() -> OpenSearch:
    return OpenSearch(OPENSEARCH_URL, timeout=OPENSEARCH_TIMEOUT)


@lru_cache(maxsize=1)
def embedder():
    from fastembed import TextEmbedding
    return TextEmbedding(EMBED_MODEL, cache_dir=FASTEMBED_CACHE_PATH)


def create_index(db: OpenSearch) -> bool:
    if db.indices.exists(index=CHUNK_INDEX):
        return False
    db.indices.create(index=CHUNK_INDEX, body={
        "settings": {
            "index.knn": True,
            "number_of_shards": INDEX_SHARDS,
            "number_of_replicas": INDEX_REPLICAS,
        },
        "mappings": {"properties": {
            "paper_id": {"type": "keyword"},
            "title": {"type": "text", "fields": {"raw": {"type": "keyword"}}},
            "filename": {"type": "keyword"},
            "year": {"type": "integer"},
            "doi": {"type": "keyword"},
            "pages": {"type": "integer"},
            "section": {"type": "text"},
            "content_type": {"type": "keyword"},
            "page_start": {"type": "integer"},
            "page_end": {"type": "integer"},
            "text": {"type": "text"},
            "embedding_text": {"type": "text", "index": False},
            "position": {"type": "integer"},
            "generation": {"type": "keyword"},
            "vector": {
                "type": "knn_vector",
                "dimension": EMBED_DIMENSION,
                "method": {"name": "hnsw", "engine": "lucene", "space_type": "cosinesimil"},
            },
        }},
    })
    return True


def paper_id(pdf: bytes) -> str:
    return hashlib.sha256(pdf).hexdigest()


def index_paper(db: OpenSearch, pid: str, filename: str, parsed: ParsedPaper) -> Paper:
    generation = hashlib.sha256(f"{pid}:{CHUNKER_VERSION}".encode()).hexdigest()
    vectors = embedder().embed([chunk.embedding_text for chunk in parsed.chunks])
    actions = []
    for position, (chunk, vector) in enumerate(zip(parsed.chunks, vectors, strict=True), 1):
        identity = hashlib.sha256(f"{pid}:{position}:{CHUNKER_VERSION}".encode()).hexdigest()
        source = {
            "paper_id": pid,
            "title": parsed.title,
            "filename": filename,
            "year": parsed.year,
            "doi": parsed.doi,
            "pages": parsed.pages,
            "position": position,
            "generation": generation,
            **chunk.model_dump(),
            "vector": vector.tolist(),
        }
        actions.append({"_index": CHUNK_INDEX, "_id": identity, "_source": source})
    helpers.bulk(db, actions, refresh="wait_for")
    db.delete_by_query(index=CHUNK_INDEX, refresh=True, body={"query": {"bool": {
        "filter": [{"term": {"paper_id": pid}}],
        "must_not": [{"term": {"generation": generation}}],
    }}})
    return Paper(
        id=pid, title=parsed.title, filename=filename, year=parsed.year, doi=parsed.doi,
        pages=parsed.pages, chunks=len(parsed.chunks), generation=generation,
    )


def list_papers(db: OpenSearch) -> list[Paper]:
    response = db.search(index=CHUNK_INDEX, body={
        "size": 0,
        "aggs": {"papers": {"terms": {"field": "paper_id", "size": 1_000}, "aggs": {
            "metadata": {"top_hits": {"size": 1, "_source": [
                "paper_id", "title", "filename", "year", "doi", "pages", "generation"
            ]}}
        }}},
    })
    papers = []
    for bucket in response["aggregations"]["papers"]["buckets"]:
        source = bucket["metadata"]["hits"]["hits"][0]["_source"]
        papers.append(Paper(
            id=source["paper_id"], title=source["title"], filename=source["filename"],
            year=source.get("year"), doi=source.get("doi"), pages=source.get("pages", 0),
            chunks=bucket["doc_count"], generation=source["generation"],
        ))
    return sorted(papers, key=lambda paper: paper.title.casefold())


def delete_paper(db: OpenSearch, pid: str) -> int:
    response = db.delete_by_query(
        index=CHUNK_INDEX, refresh=True, body={"query": {"term": {"paper_id": pid}}}
    )
    return response["deleted"]


def _rrf(*rankings: list[dict]) -> list[dict]:
    scores: dict[str, float] = {}
    hits: dict[str, dict] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, 1):
            scores[hit["_id"]] = scores.get(hit["_id"], 0) + 1 / (RRF_K + rank)
            hits[hit["_id"]] = hit
    return [hits[key] for key in sorted(scores, key=scores.get, reverse=True)]


def retrieve(db: OpenSearch, paper_ids: list[str], queries: list[Query]) -> list[dict]:
    """Fuse BM25 and semantic ranks, keeping each planned query represented."""
    found: dict[str, dict] = {}
    for query in queries:
        filters: list[dict] = [{"terms": {"paper_id": paper_ids}}]
        if not query.include_references:
            filters.append({"bool": {"must_not": [{"term": {"content_type": "reference"}}]}})
        lexical = db.search(index=CHUNK_INDEX, body={
            "size": LEXICAL_CANDIDATES,
            "_source": {"excludes": ["vector", "embedding_text", "generation"]},
            "query": {"bool": {
                "filter": filters,
                "must": [{"multi_match": {
                    "query": query.text,
                    "fields": ["text^3", "section^2", "title"],
                }}],
            }},
        })["hits"]["hits"]
        vector = next(embedder().query_embed(query.text)).tolist()
        semantic = db.search(index=CHUNK_INDEX, body={
            "size": VECTOR_CANDIDATES,
            "_source": {"excludes": ["vector", "embedding_text", "generation"]},
            "query": {"knn": {"vector": {
                "vector": vector,
                "k": VECTOR_CANDIDATES,
                "filter": {"bool": {"filter": filters}},
            }}},
        })["hits"]["hits"]
        for hit in _rrf(lexical, semantic)[:RESULTS_PER_QUERY]:
            found.setdefault(hit["_id"], {"id": hit["_id"], **hit["_source"]})
    return list(found.values())


def save_pdf(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
