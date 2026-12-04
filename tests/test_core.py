from types import SimpleNamespace

from models import Query
from parser import _content_type, _pages, _year_from_text
from response_cache import cache_key
from search import _rrf, paper_id


def test_paper_id_is_stable_and_content_based():
    assert paper_id(b"paper") == paper_id(b"paper")
    assert paper_id(b"paper") != paper_id(b"changed")


def test_rrf_rewards_overlap():
    first = [{"_id": "a"}, {"_id": "b"}]
    second = [{"_id": "b"}, {"_id": "c"}]
    assert [hit["_id"] for hit in _rrf(first, second)] == ["b", "a", "c"]


def test_parser_keeps_page_provenance_and_types():
    meta = SimpleNamespace(doc_items=[
        SimpleNamespace(label="table", prov=[SimpleNamespace(page_no=3)]),
        SimpleNamespace(label="text", prov=[SimpleNamespace(page_no=4)]),
    ])
    assert _pages(meta) == [3, 4]
    assert _content_type(meta, "Results") == "table"
    assert _content_type(meta, "References") == "reference"


def test_cache_key_changes_with_document_generation():
    base = cache_key("question", [], [{"id": "p", "generation": "1"}], "gemini", "model")
    changed = cache_key("question", [], [{"id": "p", "generation": "2"}], "gemini", "model")
    assert base != changed


def test_query_defaults_to_excluding_references():
    assert Query(text="method").include_references is False


def test_publication_year_prefers_venue_then_own_arxiv_id():
    assert _year_from_text(
        "31st Conference on Neural Information Processing Systems (NIPS 2017)",
        "arXiv:1706.03762v7",
    ) == 2017
    assert _year_from_text("Authors and abstract", "arXiv:2005.11401v4 [cs.CL]") == 2020
