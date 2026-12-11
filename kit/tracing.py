"""See what your agent did, in LangSmith or Langfuse.

Tracing is optional, and off until you add a tool's settings to .env (see
.env.example). With them every track is traced: each question becomes one
trace, with the tool calls, the searches in CockroachDB and the model calls in
it, how long each took and what it cost.

LangSmith needs no code. LangChain sends its runs there by itself once the
settings are in the environment, so this file only adds a thread, a user and
tags, and prints a link. Langfuse listens through a callback handler, which
turn() adds to the config.
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import os
import sys
import uuid
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import langsmith as ls
from langchain_core.tracers.langchain import wait_for_all_tracers

from kit import common  # noqa: F401  (importing it loads .env)

# The track that is running, such as "2_agent_memory"
TRACK = Path(sys.argv[0]).stem or "kit"
# A track with a checkpointer has a thread. The other tracks group the
# questions of one run under this id instead
SESSION = f"{TRACK}-{uuid.uuid4().hex[:8]}"
TAGS = ["cockroachdb-hackathon", TRACK]

ENVIRONMENTS = ("local", "development", "staging", "production")

# The last trace sent to each tool, for the link that finish() prints
_last: dict[str, Any] = {}


@dataclass(frozen=True)
class Target:
    """A tracing tool: whether traces go to it, and where to, or why not."""

    name: str
    on: bool
    detail: str
    # True when the tool's settings are in .env but something is missing
    broken: bool = False


def _setting(name: str) -> str:
    return os.getenv(name, "").strip()


def langsmith_target() -> Target:
    """Where LangSmith traces go, from the settings in the environment."""

    def off(why: str, broken: bool = True) -> Target:
        return Target("LangSmith", False, why, broken)

    if _setting("LANGSMITH_TRACING").lower() != "true":
        return off("LANGSMITH_TRACING is not true", broken=False)
    if not _setting("LANGSMITH_API_KEY"):
        return off("LANGSMITH_API_KEY is empty")
    project = _setting("LANGSMITH_PROJECT")
    agent = _setting("LANGSMITH_AGENT_ID")
    environment = _setting("LANGSMITH_AGENT_ENVIRONMENT")
    if not (agent or environment):
        # The older way: no agent, and the traces go to a project
        return Target("LangSmith", True, f"project '{project or 'default'}'")
    if not agent:
        return off("LANGSMITH_AGENT_ENVIRONMENT needs LANGSMITH_AGENT_ID as well")
    if not environment:
        return off("LANGSMITH_AGENT_ID needs LANGSMITH_AGENT_ENVIRONMENT as well")
    if environment.lower() not in ENVIRONMENTS:
        return off(
            f"LANGSMITH_AGENT_ENVIRONMENT must be one of {', '.join(ENVIRONMENTS)}"
        )
    if not hasattr(ls, "agent_address"):
        return off(
            "LANGSMITH_AGENT_ID needs langsmith 0.14.9 or newer. "
            "Run: pip install -r requirements.txt"
        )
    if project:
        # LangSmith takes an agent or a project, not both
        return off(
            "LANGSMITH_PROJECT and LANGSMITH_AGENT_ID are both set. "
            "Remove LANGSMITH_PROJECT"
        )
    return Target(
        "LangSmith", True, f"agent '{agent}', environment '{environment.lower()}'"
    )


def _agent_address() -> Any:
    """The agent and environment LangSmith files traces under. None for a project."""
    agent = _setting("LANGSMITH_AGENT_ID")
    if not (agent and langsmith_target().on):
        return None
    return ls.agent_address(agent, _setting("LANGSMITH_AGENT_ENVIRONMENT"))


def langfuse_target() -> Target:
    """Where Langfuse traces go, from the settings in the environment."""

    def off(why: str, broken: bool = True) -> Target:
        return Target("Langfuse", False, why, broken)

    public, secret = _setting("LANGFUSE_PUBLIC_KEY"), _setting("LANGFUSE_SECRET_KEY")
    if not (public or secret):
        return off(
            "LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are not set", broken=False
        )
    if not (public and secret):
        return off("set both LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY")
    if importlib.util.find_spec("langfuse") is None:
        return off("the langfuse package is not installed. Run: pip install langfuse")
    try:
        langfuse = importlib.import_module("langfuse")
        importlib.import_module("langfuse.langchain")
        if not hasattr(langfuse, "propagate_attributes"):
            raise ImportError
    except ImportError:
        return off("the langfuse package is too old. Run: pip install -U langfuse")
    host = (
        _setting("LANGFUSE_BASE_URL")
        or _setting("LANGFUSE_HOST")
        or "https://cloud.langfuse.com"
    )
    return Target("Langfuse", True, host)


def targets() -> list[Target]:
    return [langsmith_target(), langfuse_target()]


def status() -> list[str]:
    """A line for each tool that is on, or whose settings need a fix."""
    return [
        f"Tracing: {target.name} ({target.detail})"
        if target.on
        else f"Tracing: {target.name} is off ({target.detail})"
        for target in targets()
        if target.on or target.broken
    ]


@contextmanager
def turn(
    config: dict | None = None, *, user_id: str | None = None
) -> Iterator[dict | None]:
    """The config for one question, with what the tracing tools need added.

    Without tracing settings the config comes back as it is.
    """
    smith, fuse = targets()
    if not (smith.on or smith.broken or fuse.on):
        yield config
        return

    config = dict(config or {})
    thread = (config.get("configurable") or {}).get("thread_id") or SESSION
    tags = [*config.get("tags", []), *TAGS]
    # Name the trace after the track. Without a name it is called LangGraph
    config.setdefault("run_name", TRACK)
    handler = None
    with ExitStack() as stack:
        if smith.on:
            # LangSmith groups traces into threads by a thread_id in the
            # metadata. LangGraph adds one when there is a checkpointer. This
            # covers the tracks without one
            who = {"user_id": user_id} if user_id else {}
            config["metadata"] = {
                "thread_id": thread,
                **who,
                **config.get("metadata", {}),
            }
            config["tags"] = tags
            # The id of the first run is the id of the trace. finish() links to it
            _last["LangSmith"] = config["run_id"] = ls.uuid7()
        elif smith.broken:
            # Half-filled settings would only produce warnings. Send nothing
            stack.enter_context(ls.tracing_context(enabled=False))
        if fuse.on:
            from langfuse import propagate_attributes
            from langfuse.langchain import CallbackHandler

            handler = CallbackHandler()
            config["callbacks"] = [*config.get("callbacks", []), handler]
            # Langfuse calls a conversation a session. Use the thread's id for it
            stack.enter_context(
                propagate_attributes(session_id=thread, user_id=user_id, tags=tags)
            )
        yield config
    if handler is not None and handler.last_trace_id:
        _last["Langfuse"] = handler.last_trace_id


def _langsmith_link(run_id: uuid.UUID) -> str:
    """The trace's page in LangSmith, or where to look for it."""
    where = f"look for it under {langsmith_target().detail} in LangSmith"
    agent = _agent_address()
    if agent is None:
        return where

    async def link() -> str:
        client = ls.Client()
        project = await client.sessions.resolve(**agent)
        found = await client.runs.get_url(
            str(run_id), project_id=str(project.session_id), trace_id=str(run_id)
        )
        return found.url

    try:
        return asyncio.run(link())
    except Exception as error:  # noqa: BLE001 (a link is a nicety, never a reason to fail)
        return f"{where} (no direct link: {type(error).__name__})"


def finish() -> None:
    """Send what is still queued, and print a link to the last trace."""
    if "LangSmith" in _last:
        # Traces go out in the background. Wait, or a short script exits first
        wait_for_all_tracers()
        print(f"LangSmith trace: {_langsmith_link(_last.pop('LangSmith'))}")
    if "Langfuse" in _last:
        from langfuse import get_client

        trace_id = _last.pop("Langfuse")
        try:
            client = get_client()
            client.flush()
            link = client.get_trace_url(trace_id=trace_id)
        except Exception as error:  # noqa: BLE001 (as above: never a reason to fail)
            link = f"look for it in your Langfuse project (no direct link: {type(error).__name__})"
        print(f"Langfuse trace: {link or 'look for it in your Langfuse project'}")


def check() -> list[tuple[bool, str]]:
    """Sign in to each tool that has settings. Used by check_setup.py.

    Returns a line to print for each tool, and whether it passed.
    """
    smith, fuse = targets()
    if not (smith.on or smith.broken or fuse.on or fuse.broken):
        line = (
            "Tracing: off. It is optional: add LangSmith or Langfuse settings "
            "to .env to see what your agent did"
        )
        return [(True, line)]
    results = []
    if smith.on or smith.broken:
        results.append(_check_langsmith(smith))
    if fuse.on or fuse.broken:
        results.append(_check_langfuse(fuse))
    return results


def _check_langsmith(target: Target) -> tuple[bool, str]:
    if target.broken:
        return False, f"LangSmith: {target.detail}"
    agent = _agent_address()
    if agent is None:
        hint = (
            "Set LANGSMITH_AGENT_ID and LANGSMITH_AGENT_ENVIRONMENT to file "
            "traces under an agent"
        )
        return True, f"LangSmith: on ({target.detail}), not checked. {hint}"
    try:
        # One small request. It fails for a key or an agent LangSmith does not know
        asyncio.run(ls.Client().sessions.resolve(**agent))
    except Exception as error:  # noqa: BLE001
        hint = (
            "Check LANGSMITH_API_KEY, and that the agent has this ID and this "
            "environment. An account outside the US region also needs "
            "LANGSMITH_ENDPOINT"
        )
        return False, f"LangSmith: failed ({type(error).__name__}). {hint}"
    return True, f"LangSmith: OK ({target.detail})"


def _check_langfuse(target: Target) -> tuple[bool, str]:
    if target.broken:
        return False, f"Langfuse: {target.detail}"
    try:
        from langfuse import get_client

        if not get_client().auth_check():
            raise PermissionError
    except Exception as error:  # noqa: BLE001
        hint = (
            "Check the two keys, and that LANGFUSE_BASE_URL is your Langfuse "
            "region or host"
        )
        return False, f"Langfuse: failed ({type(error).__name__}). {hint}"
    return True, f"Langfuse: OK ({target.detail})"
