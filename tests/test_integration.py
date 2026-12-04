import os

import pytest

from search import CHUNK_INDEX, client, create_index


@pytest.mark.integration
def test_opensearch_index_is_available():
    if os.getenv("RUN_INTEGRATION_TESTS") != "1":
        pytest.skip("Set RUN_INTEGRATION_TESTS=1 with OpenSearch running.")
    db = client()
    create_index(db)
    assert db.indices.exists(index=CHUNK_INDEX)
