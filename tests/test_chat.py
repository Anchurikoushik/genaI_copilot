import json
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, ToolMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chat import ChatService
from database import query_commerce
from retrieval import retrieve


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("EMBEDDING_MODE", "local")
    return ChatService(db_path=tmp_path / "test.sqlite3")


def test_database_operations(service, tmp_path):
    path = tmp_path / "test.sqlite3"

    assert query_commerce("orders", order_id=1002, path=path)["rows"][0]["status"] == "shipped"
    assert query_commerce("inventory", product="Desk Lamp", path=path)["rows"][0]["stock"] == 7
    assert query_commerce("sales_summary", path=path)["rows"][0]["total_usd"] == 402.0
    assert query_commerce("top_customers", path=path)["rows"][0]["customer"] == "Mia Chen"
    assert query_commerce("orders", customer="Nobody", path=path)["rows"] == []


def test_retrieval_and_demo(service):
    matches = retrieve(service.store, "unused products return refund original payment")
    assert matches[0]["citation"].startswith("returns.md#")

    result = service.answer("What is the status of order 1002?")
    assert result["trace"][0]["tool"] == "query_database"
    assert "shipped" in result["answer"]

    result = service.answer("What is the return policy for order 1001?")
    assert [x["tool"] for x in result["trace"]] == [
        "query_database",
        "search_documents",
    ]
    assert "returns.md#" in result["answer"]


def test_model_tool_loop(service):
    class FakeModel:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            if isinstance(messages[-1], ToolMessage):
                assert json.loads(messages[-1].content)["rows"][0]["status"] == "shipped"
                return AIMessage(content="Order 1002 has shipped.")

            return AIMessage(
                content="",
                tool_calls=[{
                    "name": "query_database",
                    "args": {"operation": "orders", "order_id": 1002},
                    "id": "call_1",
                    "type": "tool_call",
                }],
            )

    service.bound_model = FakeModel()

    result = service.answer(
        "Where is order 1002?",
        [{"role": "user", "content": "Hello"}],
    )

    assert result["answer"] == "Order 1002 has shipped."
    assert result["trace"][0]["tool"] == "query_database"