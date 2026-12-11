"""The tracing settings, and what they add to a question.

These tests need no database and no API key, and they send no traces:

    pytest -q tests/test_tracing.py
"""

from __future__ import annotations

import asyncio
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

import langsmith as ls
import pytest
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.tracers.context import collect_runs
from langgraph.checkpoint.memory import InMemorySaver

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kit import tracing
from kit.chat import ask
from kit.common import OfflineChatModel

SETTINGS = [
    "LANGSMITH_TRACING",
    "LANGSMITH_TRACING_V2",
    "LANGSMITH_API_KEY",
    "LANGSMITH_AGENT_ID",
    "LANGSMITH_AGENT_ENVIRONMENT",
    "LANGSMITH_PROJECT",
    "LANGSMITH_ENDPOINT",
    "LANGCHAIN_TRACING_V2",
    "LANGCHAIN_API_KEY",
    "LANGCHAIN_PROJECT",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_BASE_URL",
    "LANGFUSE_HOST",
]


@pytest.fixture(autouse=True)
def no_settings(monkeypatch: pytest.MonkeyPatch):
    """Start each test without tracing settings, whatever your .env holds."""
    for name in SETTINGS:
        monkeypatch.delenv(name, raising=False)
    # The LangSmith SDK remembers the settings it has read
    ls.utils.get_env_var.cache_clear()
    tracing._last.clear()
    yield
    ls.utils.get_env_var.cache_clear()
    tracing._last.clear()


def langsmith_settings(monkeypatch: pytest.MonkeyPatch, **settings: str) -> None:
    """Turn LangSmith on with a made-up key, plus the settings given."""
    values = {"TRACING": "true", "API_KEY": "lsv2_made_up", **settings}
    for name, value in values.items():
        monkeypatch.setenv(f"LANGSMITH_{name}", value)
    ls.utils.get_env_var.cache_clear()


@dataclass
class Context:
    user_id: str


@tool
def search_docs(query: str) -> str:
    """Search the help docs."""
    return f"Nothing about {query}."


def test_without_settings_nothing_changes(capsys: pytest.CaptureFixture) -> None:
    config = {"configurable": {"thread_id": "trip-1"}}
    assert tracing.status() == []
    with tracing.turn(config) as traced:
        assert traced is config
    with tracing.turn(None) as traced:
        assert traced is None
    tracing.finish()
    assert capsys.readouterr().out == ""
    [(passed, line)] = tracing.check()
    assert passed and line.startswith("Tracing: off. It is optional")


def test_langsmith_files_traces_under_an_agent(monkeypatch) -> None:
    langsmith_settings(monkeypatch, AGENT_ID="support-bot", AGENT_ENVIRONMENT="Local")
    assert tracing.status() == [
        "Tracing: LangSmith (agent 'support-bot', environment 'local')"
    ]


def test_langsmith_without_an_agent_uses_a_project(monkeypatch) -> None:
    langsmith_settings(monkeypatch)
    assert tracing.status() == ["Tracing: LangSmith (project 'default')"]
    langsmith_settings(monkeypatch, PROJECT="hackathon")
    assert tracing.status() == ["Tracing: LangSmith (project 'hackathon')"]


@pytest.mark.parametrize(
    ("settings", "says"),
    [
        ({"API_KEY": ""}, "LANGSMITH_API_KEY is empty"),
        (
            {"AGENT_ID": "support-bot"},
            "LANGSMITH_AGENT_ID needs LANGSMITH_AGENT_ENVIRONMENT as well",
        ),
        (
            {"AGENT_ENVIRONMENT": "local"},
            "LANGSMITH_AGENT_ENVIRONMENT needs LANGSMITH_AGENT_ID as well",
        ),
        (
            {"AGENT_ID": "support-bot", "AGENT_ENVIRONMENT": "prod"},
            "must be one of local, development, staging, production",
        ),
        (
            {
                "AGENT_ID": "support-bot",
                "AGENT_ENVIRONMENT": "local",
                "PROJECT": "hackathon",
            },
            "Remove LANGSMITH_PROJECT",
        ),
    ],
)
def test_half_filled_langsmith_settings_say_what_to_fix_and_send_nothing(
    monkeypatch, settings: dict[str, str], says: str
) -> None:
    langsmith_settings(monkeypatch, **settings)
    [line] = tracing.status()
    assert line.startswith("Tracing: LangSmith is off (") and says in line
    [(passed, line)] = tracing.check()
    assert not passed and line.startswith("LangSmith: ") and says in line
    assert ls.utils.tracing_is_enabled()  # LANGSMITH_TRACING is true, but
    with tracing.turn({"tags": ["mine"]}) as traced:
        assert not ls.utils.tracing_is_enabled()  # a question sends nothing
        assert traced == {"tags": ["mine"], "run_name": tracing.TRACK}


def test_a_question_carries_its_thread_user_and_tags(monkeypatch) -> None:
    langsmith_settings(monkeypatch, AGENT_ID="support-bot", AGENT_ENVIRONMENT="local")
    agent = create_agent(
        OfflineChatModel(),
        tools=[search_docs],
        context_schema=Context,
        checkpointer=InMemorySaver(),
    )

    def traced_ask(config: dict | None):
        """Ask once and return the agent's run, the one a trace starts with.

        Nothing is sent. The runs are collected here instead.
        """
        with ls.tracing_context(enabled=False), collect_runs() as runs:
            ask(
                agent, "Can I return my boots?", config=config, context=Context("alice")
            )
        # The model call and the tool call carry the thread and the tags too
        assert {run.run_type for run in runs.traced_runs} == {"chain", "llm", "tool"}
        for run in runs.traced_runs:
            assert run.metadata["user_id"] == "alice"
            assert "cockroachdb-hackathon" in run.tags
        # The agent's run has the id that finish() links to
        [agent_run] = [
            r for r in runs.traced_runs if r.id == tracing._last["LangSmith"]
        ]
        assert agent_run.run_type == "chain" and agent_run.name == tracing.TRACK
        return agent_run

    # A track with a checkpointer: its thread is the thread of the trace
    run = traced_ask({"configurable": {"thread_id": "trip-1"}, "tags": ["tenant-acme"]})
    assert run.metadata["thread_id"] == "trip-1"
    assert {"tenant-acme", "cockroachdb-hackathon", tracing.TRACK} <= set(run.tags)

    # A track without one: the questions of this run share an id
    agent = create_agent(
        OfflineChatModel(), tools=[search_docs], context_schema=Context
    )
    first, second = traced_ask(None), traced_ask(None)
    assert (
        first.metadata["thread_id"] == second.metadata["thread_id"] == tracing.SESSION
    )
    assert first.id != second.id


def test_langfuse_needs_both_keys_and_its_package(monkeypatch) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-made-up")
    assert tracing.status() == [
        "Tracing: Langfuse is off (set both LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY)"
    ]
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-made-up")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    [line] = tracing.status()
    assert "the langfuse package is not installed. Run: pip install langfuse" in line
    [(passed, line)] = tracing.check()
    assert not passed and line.startswith("Langfuse: the langfuse package")


def test_langfuse_gets_its_handler_and_host(monkeypatch) -> None:
    handler_class = pytest.importorskip("langfuse.langchain").CallbackHandler
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-made-up")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-made-up")
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "false")  # send nothing
    assert tracing.status() == ["Tracing: Langfuse (https://cloud.langfuse.com)"]
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://localhost:3000")
    assert tracing.status() == ["Tracing: Langfuse (http://localhost:3000)"]

    config = {"configurable": {"thread_id": "trip-1"}}
    with tracing.turn(config, user_id="alice") as traced:
        [handler] = traced["callbacks"]
        assert isinstance(handler, handler_class)
        assert traced["configurable"] == {"thread_id": "trip-1"}
    assert "callbacks" not in config  # the caller's config is left alone


def test_a_link_that_cannot_be_made_does_not_stop_the_chat(monkeypatch, capsys) -> None:
    langsmith_settings(monkeypatch, AGENT_ID="support-bot", AGENT_ENVIRONMENT="local")

    def refuse(request):
        request.close()
        raise ConnectionError

    monkeypatch.setattr(asyncio, "run", refuse)  # LangSmith cannot be reached
    tracing._last["LangSmith"] = ls.uuid7()
    tracing.finish()
    assert capsys.readouterr().out == (
        "LangSmith trace: look for it under agent 'support-bot', environment "
        "'local' in LangSmith (no direct link: ConnectionError)\n"
    )

    langfuse = pytest.importorskip("langfuse")

    class Unreachable:
        def flush(self) -> None:
            raise ConnectionError

    monkeypatch.setattr(langfuse, "get_client", Unreachable)
    tracing._last["Langfuse"] = "0af7651916cd43dd8448eb211c80319c"
    tracing.finish()
    assert capsys.readouterr().out == (
        "Langfuse trace: look for it in your Langfuse project "
        "(no direct link: ConnectionError)\n"
    )
