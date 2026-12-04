"""Four-week cache for grounded answers."""
import hashlib
import json
from datetime import UTC, datetime, timedelta

from opensearchpy import NotFoundError, OpenSearch

from config import CACHE_INDEX, CACHE_RETENTION_DAYS, CACHE_VERSION, INDEX_REPLICAS, INDEX_SHARDS
from models import ChatResponse


def create_cache_index(db: OpenSearch) -> bool:
    if db.indices.exists(index=CACHE_INDEX):
        return False
    db.indices.create(index=CACHE_INDEX, body={
        "settings": {"number_of_shards": INDEX_SHARDS, "number_of_replicas": INDEX_REPLICAS},
        "mappings": {"properties": {
            "expires_at": {"type": "date"},
            "response": {"type": "object", "enabled": False},
        }},
    })
    return True


def cache_key(question: str, history: list[dict], papers: list[dict], provider: str, model: str) -> str:
    value = {
        "version": CACHE_VERSION,
        "question": question,
        "history": history,
        "papers": sorted(papers, key=lambda paper: paper["id"]),
        "provider": provider,
        "model": model,
    }
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def get_cached(db: OpenSearch, key: str) -> ChatResponse | None:
    try:
        document = db.get(index=CACHE_INDEX, id=key)["_source"]
    except NotFoundError:
        return None
    if datetime.fromisoformat(document["expires_at"]) <= datetime.now(UTC):
        db.delete(index=CACHE_INDEX, id=key, refresh=True)
        return None
    return ChatResponse.model_validate(document["response"]).model_copy(update={"cached": True})


def set_cached(db: OpenSearch, key: str, response: ChatResponse) -> None:
    expires = datetime.now(UTC) + timedelta(days=CACHE_RETENTION_DAYS)
    db.index(index=CACHE_INDEX, id=key, refresh=True, body={
        "expires_at": expires.isoformat(),
        "response": response.model_dump(),
    })
