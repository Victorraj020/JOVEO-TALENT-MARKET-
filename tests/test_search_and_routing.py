"""Tests for search routing, broadening retry limit (max 2), and empty results."""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver

from conftest import FakeAdzunaClient, make_sample_postings
from scout.graph import build_scout_graph
from scout.models import JobPosting


def test_broadening_stops_at_max_two_retries_when_insufficient():
    # Return only 2 postings per call (< min_relevant_postings=10)
    small_batch = [
        JobPosting(
            posting_id="only-1",
            title="Niche Bioinformatician",
            employer="BioLab",
            location="Boise, ID",
            description="Python and SQL",
        ),
        JobPosting(
            posting_id="only-2",
            title="Genomics Specialist",
            employer="GeneCorp",
            location="Boise, ID",
            description="R and Python",
        ),
    ]
    fake_client = FakeAdzunaClient([small_batch, small_batch, small_batch])
    graph = build_scout_graph(checkpointer=MemorySaver(), jobs_client=fake_client)
    config = {"configurable": {"thread_id": "thread-retry-limit"}}

    result = graph.invoke(
        {
            "thread_id": "thread-retry-limit",
            "role": "Bioinformatician",
            "location": "Boise, ID",
            "preferred_currency": "USD",
            "data_mode": "mock_demo",
        },
        config=config,
    )

    assert result["status"] == "completed"
    assert result["retry_count"] == 2
    assert len(result["search_attempts"]) == 3  # initial + 2 retries
    assert any("exhausted" in w.lower() for w in result["warnings"])


def test_empty_results_handled_without_fabrication():
    fake_client = FakeAdzunaClient([[], [], []])
    graph = build_scout_graph(checkpointer=MemorySaver(), jobs_client=fake_client)
    config = {"configurable": {"thread_id": "thread-empty"}}

    result = graph.invoke(
        {
            "thread_id": "thread-empty",
            "role": "Quantum Sommelier",
            "location": "Smallville",
            "preferred_currency": "USD",
            "data_mode": "mock_demo",
        },
        config=config,
    )

    assert result["status"] == "completed"
    assert result["market_brief"]["demand"]["total_unique_postings"] == 0
    assert result["market_brief"]["compensation"]["disclosed_count"] == 0
    assert result["retry_count"] == 2

