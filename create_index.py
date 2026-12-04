"""Create the OpenSearch indexes without changing existing data."""
from response_cache import create_cache_index
from search import client, create_index


if __name__ == "__main__":
    db = client()
    print({"chunks_created": create_index(db), "cache_created": create_cache_index(db)})
