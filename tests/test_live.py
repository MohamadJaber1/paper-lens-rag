import os

import pytest

from llm import complete
from models import Route


@pytest.mark.live
def test_configured_provider_returns_typed_json():
    if os.getenv("RUN_LIVE_TESTS") != "1":
        pytest.skip("Set RUN_LIVE_TESTS=1 to spend provider quota.")
    result = complete(
        "Mark scientific-paper questions as relevant.",
        {"request": "What method does the paper use?"},
        Route,
    )
    assert result.relevant is True
    assert result.question
