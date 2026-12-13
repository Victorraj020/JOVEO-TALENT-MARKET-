"""Tests for state initialization, clear vs ambiguous intake, interrupt(), and same-thread resume."""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from conftest import FakeAdzunaClient, make_sample_postings
from scout.graph import build_scout_graph


def test_clear_request_skips_clarification():
    fake_client = FakeAdzunaClient([make_sample_postings(15, prefix="Data Analyst")])
    graph = build_scout_graph(checkpointer=MemorySaver(), jobs_client=fake_client)
    config = {"configurable": {"thread_id": "thread-clear-1"}}

    result = graph.invoke(
        {
            "thread_id": "thread-clear-1",
            "role": "Data Analyst",
            "location": "Bangalore",
            "seniority": "Mid",
            "work_mode": "Hybrid",
            "preferred_currency": "INR",
            "data_mode": "mock_demo",
        },
        config=config,
    )

    assert "__interrupt__" not in result
    assert result["needs_clarification"] is False
    assert result["status"] == "completed"
    assert result["market_brief"]["run_notes"]["clarification_qa"] == []
    assert result["market_brief"]["demand"]["total_unique_postings"] > 0


def test_ambiguous_request_triggers_interrupt_and_resumes_same_thread():
    fake_client = FakeAdzunaClient([make_sample_postings(12, prefix="Software Engineer")])
    saver = MemorySaver()
    graph = build_scout_graph(checkpointer=saver, jobs_client=fake_client)
    thread_id = "thread-ambig-1"
    config = {"configurable": {"thread_id": thread_id}}

    # Initial invoke should pause at clarify_request
    paused = graph.invoke(
        {
            "thread_id": thread_id,
            "role": "Engineer",
            "location": "Texas",
            "seniority": "Any",
            "work_mode": "Any",
            "preferred_currency": "USD",
            "data_mode": "mock_demo",
        },
        config=config,
    )

    assert "__interrupt__" in paused
    intr = paused["__interrupt__"][0].value
    assert intr["type"] == "clarification_request"
    assert 1 <= len(intr["questions"]) <= 3

    snapshot = graph.get_state(config)
    assert snapshot.next == ("clarify_request",)

    # Resume on the exact same thread_id with Command(resume=...)
    resumed = graph.invoke(
        Command(resume={"answers": ["Software", "Austin, TX", "Senior Hybrid"]}),
        config=config,
    )

    assert "__interrupt__" not in resumed
    assert resumed["status"] == "completed"
    assert resumed["thread_id"] == thread_id
    qa = resumed["market_brief"]["run_notes"]["clarification_qa"]
    assert len(qa) == len(intr["questions"])
    assert "Software" in resumed["role"]
    assert resumed["location"] == "Austin, TX"
    analyzed = resumed["market_brief"]["run_notes"]["analyzed_request"]
    assert "Software" in analyzed["role"]
    assert analyzed["location"] == "Austin, TX"
    assert "Engineer" in resumed["market_brief"]["run_notes"]["original_request"]["role"]


def test_vague_clarification_answer_handled_gracefully():
    fake_client = FakeAdzunaClient([make_sample_postings(12, prefix="Engineer")])
    graph = build_scout_graph(checkpointer=MemorySaver(), jobs_client=fake_client)
    config = {"configurable": {"thread_id": "thread-vague-ans"}}

    paused = graph.invoke(
        {
            "thread_id": "thread-vague-ans",
            "role": "Engineer",
            "location": "Texas",
            "preferred_currency": "USD",
            "data_mode": "mock_demo",
        },
        config=config,
    )
    assert "__interrupt__" in paused

    resumed = graph.invoke(
        Command(resume={"answers": ["not sure", "anything", "idk"]}),
        config=config,
    )
    assert resumed["status"] == "completed"
    assert len(resumed["missing_information"]) >= 1
    assert any("vague" in w.lower() for w in resumed["warnings"])


def test_second_pause_approves_and_edits_search_plan():
    fake_client = FakeAdzunaClient([make_sample_postings(12, prefix="Data Analyst")])
    graph = build_scout_graph(checkpointer=MemorySaver(), jobs_client=fake_client)
    config = {"configurable": {"thread_id": "thread-plan-approval"}}

    paused = graph.invoke(
        {
            "thread_id": "thread-plan-approval",
            "role": "Data Analyst",
            "location": "Bangalore",
            "preferred_currency": "INR",
            "require_plan_approval": True,
            "data_mode": "mock_demo",
        },
        config=config,
    )
    assert "__interrupt__" in paused
    intr = paused["__interrupt__"][0].value
    assert intr["type"] == "plan_approval"

    resumed = graph.invoke(
        Command(resume={"primary_query": "Analytics Engineer", "location": "Bangalore"}),
        config=config,
    )
    assert resumed["status"] == "completed"
    assert resumed["search_plan"]["primary_query"] == "Analytics Engineer"


def test_long_term_store_remembers_currency_across_runs():
    fake_client = FakeAdzunaClient([make_sample_postings(12, prefix="Data Analyst")])
    store = InMemoryStore()
    graph = build_scout_graph(checkpointer=MemorySaver(), jobs_client=fake_client, store=store)

    # Run 1: user sets preferred_currency = "GBP"
    res1 = graph.invoke(
        {
            "thread_id": "thread-store-1",
            "user_id": "alice",
            "role": "Data Analyst",
            "location": "London",
            "preferred_currency": "GBP",
            "data_mode": "mock_demo",
        },
        config={"configurable": {"thread_id": "thread-store-1"}},
    )
    assert res1["preferred_currency"] == "GBP"

    # Run 2: new thread, preferred_currency omitted ("AUTO") -> recalled from InMemoryStore
    res2 = graph.invoke(
        {
            "thread_id": "thread-store-2",
            "user_id": "alice",
            "role": "Data Analyst",
            "location": "London",
            "preferred_currency": "AUTO",
            "data_mode": "mock_demo",
        },
        config={"configurable": {"thread_id": "thread-store-2"}},
    )
    assert res2["preferred_currency"] == "GBP"

