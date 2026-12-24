"""An A2A agent for the crash tests: a server of its own, which outlives the runs that ask it. A
task works until a file called ``go`` is in the folder; then it answers, or fails if the file says
so. While one called ``mute`` is there, a task says nothing, not even its name. Every task, and every
subscriber to one, is logged there.

    python a2a_agent.py <port> <folder>
"""

import asyncio
import sys
from pathlib import Path
from typing import Any

import uvicorn
from a2a.server.agent_execution import AgentExecutor
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    Part,
    Task,
    TaskState,
    TaskStatus,
)
from starlette.applications import Starlette

PORT, FOLDER = int(sys.argv[1]), Path(sys.argv[2])


def log(line: str) -> None:
    with (FOLDER / "agent.log").open("a") as out:
        out.write(line + "\n")


class Agent(AgentExecutor):
    async def execute(self, context: Any, queue: Any) -> None:
        log("started")
        while (FOLDER / "mute").exists():
            await asyncio.sleep(0.02)
        await queue.enqueue_event(
            Task(
                id=context.task_id,
                context_id=context.context_id,
                status=TaskStatus(state=TaskState.TASK_STATE_WORKING),
                history=[context.message],
            )
        )
        while not (FOLDER / "go").exists():
            await asyncio.sleep(0.02)
        task = TaskUpdater(queue, context.task_id, context.context_id)
        if (FOLDER / "go").read_text() == "fail":
            await task.failed(task.new_agent_message([Part(text="no apples")]))
        else:
            await task.add_artifact([Part(text=f"{context.get_user_input()}: 7")])
            await task.complete()
        log("ended")

    async def cancel(self, context: Any, queue: Any) -> None:
        raise NotImplementedError


class Handler(DefaultRequestHandler):
    async def on_subscribe_to_task(self, *args: Any, **kwargs: Any) -> Any:
        log("followed")
        async for event in super().on_subscribe_to_task(*args, **kwargs):
            yield event


endpoint = f"http://127.0.0.1:{PORT}/a2a"
card = AgentCard(
    name="counter",
    description="Counts",
    version="1",
    supported_interfaces=[
        AgentInterface(url=endpoint, protocol_binding="JSONRPC", protocol_version="1.0")
    ],
    capabilities=AgentCapabilities(streaming=True),
    default_input_modes=["text/plain"],
    default_output_modes=["text/plain"],
    skills=[AgentSkill(id="count", name="count", description="Counts", tags=["count"])],
)
handler = Handler(agent_executor=Agent(), task_store=InMemoryTaskStore(), agent_card=card)
routes = [*create_agent_card_routes(card), *create_jsonrpc_routes(handler, "/a2a")]
uvicorn.run(
    Starlette(routes=routes), host="127.0.0.1", port=PORT, log_level="error", access_log=False
)
