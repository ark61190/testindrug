import asyncio

import pytest
from fastapi.testclient import TestClient

from drug_agent.api.app import app
from drug_agent.models import QueryRequest
from drug_agent.service import DrugAgentService
from drug_agent.session import InMemorySessionStore
from tests.fakes import FakeJavaMCP


@pytest.mark.asyncio
async def test_same_session_id_reuses_private_state_but_response_does_not_serialize_it():
    service = DrugAgentService(FakeJavaMCP(), sessions=InMemorySessionStore())

    first = await service.handle(QueryRequest(session_id="page-1", message="Is Lipitor covered?", plan_name="Gold"))
    assert first.status in {"needs_input", "completed"}
    public = first.model_dump()
    assert "session_context" not in public
    assert "results" not in public
    assert "pending_selection" not in public

    stored = await service.sessions.load("page-1")
    assert stored.get("plan_code")
    assert stored.get("service_type")


@pytest.mark.asyncio
async def test_new_page_session_id_does_not_see_previous_page_state():
    service = DrugAgentService(FakeJavaMCP(), sessions=InMemorySessionStore())
    await service.handle(QueryRequest(session_id="old-page", message="Is Lipitor covered?", plan_name="Gold"))

    fresh = await service.handle(QueryRequest(session_id="new-page", message="What tier is it?"))
    assert fresh.status == "needs_input"
    assert "health insurance plan" in fresh.answer.lower()
    assert await service.sessions.contains("old-page") is True
    assert await service.sessions.contains("new-page") is True


@pytest.mark.asyncio
async def test_clear_session_discards_all_private_context():
    service = DrugAgentService(FakeJavaMCP(), sessions=InMemorySessionStore())
    await service.handle(QueryRequest(session_id="page-2", message="Is Lipitor covered?", plan_name="Gold"))
    assert await service.sessions.contains("page-2")

    await service.sessions.clear("page-2")
    assert not await service.sessions.contains("page-2")
    assert await service.sessions.load("page-2") == {}


@pytest.mark.asyncio
async def test_session_ttl_expiration(monkeypatch):
    clock = {"now": 100.0}
    monkeypatch.setattr("drug_agent.session.time.monotonic", lambda: clock["now"])
    store = InMemorySessionStore(ttl_seconds=5)
    await store.save("ttl-page", {"plan_code": "PRIVATE"})
    assert (await store.load("ttl-page"))["plan_code"] == "PRIVATE"

    clock["now"] = 106.0
    assert await store.load("ttl-page") == {}
    assert not await store.contains("ttl-page")


def test_fastapi_response_never_contains_private_state_or_internal_results(monkeypatch):
    class StubService:
        async def handle(self, request):
            from drug_agent.models import QueryResponse
            return QueryResponse(
                status="completed",
                answer="Lipitor is covered.",
                intent="coverage",
                trace_id="trace-1",
                results=[{"drugId": "PRIVATE-NDC", "planCode": "PRIVATE-PLAN"}],
                session_context={"pharmacyNpi": "PRIVATE-NPI"},
            )

    from drug_agent.dependencies import get_service
    app.dependency_overrides[get_service] = lambda: StubService()
    try:
        response = TestClient(app).post(
            "/v1/drug-agent/query",
            json={"session_id": "page-api", "user_message": "Is Lipitor covered?"},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["answer"] == "Lipitor is covered."
        assert "session_context" not in payload
        assert "results" not in payload
        assert "pending_selection" not in payload
        text = response.text
        assert "PRIVATE-NDC" not in text
        assert "PRIVATE-PLAN" not in text
        assert "PRIVATE-NPI" not in text
    finally:
        app.dependency_overrides.clear()
