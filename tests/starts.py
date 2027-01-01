"""Starts of a durable run, each in a process of its own, which can die at any of its records.

A server process imports Kedi once and forks for every start: a start takes a moment, and leaves
nothing in memory for the next one. Python takes ``PYTHONHASHSEED`` when a process begins, so each
seed has a server of its own.

The model is scripted. It says what it was asked (``ok: <the prompt>``), and calls the tools that a
prompt names: ``CALL send {"to": "Ada"}``, all of them in one answer.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import suppress
from dataclasses import dataclass
from functools import cache
from importlib import import_module
from itertools import count
from pathlib import Path
from typing import Any

DIED = 17
"""The exit code of a start that was cut."""

SEND = """
def send(what):
    with open("sent", "a") as out:
        out.write(f"{what}\\n")
"""
"""What a program does to the world: :attr:`Start.sent` has it."""


@dataclass(frozen=True)
class Start:
    """What one start of a run came to."""

    exit: int
    result: str | None
    error: str | None
    records: int  # how many steps it recorded as ended
    asked: list[str]  # the prompts it sent
    stdout: str
    stderr: str
    sent: list[str]  # all that the starts in this folder did to the world so far

    @property
    def died(self) -> bool:
        return self.exit == DIED


class Folder:
    """A program and what it reads, in a folder of its own."""

    def __init__(self, path: Path, program: str, files: dict[str, str] | None = None) -> None:
        self.path = path
        path.mkdir(parents=True)
        self.write(files or {})
        self.program = program

    @property
    def program(self) -> str:
        return (self.path / "program.kedi").read_text()

    @program.setter
    def program(self, source: str) -> None:
        self.write({"program.kedi": source})

    def write(self, files: dict[str, str]) -> None:
        for name, text in files.items():
            (self.path / name).parent.mkdir(parents=True, exist_ok=True)
            (self.path / name).write_text(text)

    def copy(self, name: str) -> Folder:
        other = Folder.__new__(Folder)
        other.path = self.path.with_name(name)
        shutil.copytree(self.path, other.path)
        return other

    def start(
        self,
        *,
        dies_at: int | None = None,
        fails: tuple[str, ...] = (),
        seed: int = 1,
        env: dict[str, str] | None = None,
        mode: str = "direct",
        script: str = "starts",
        **options: Any,
    ) -> Start:
        """Start the run. ``dies_at``: the process dies once that many steps are on disk as ended.
        ``fails``: the provider answers prompts that hold one of these with an error. ``script``:
        whose model answers, that of this module or of ``test_programs``."""
        ask = {
            "folder": str(self.path),
            "dies_at": dies_at,
            "fails": fails,
            "script": script,
            "env": env or {},
            "options": {"mode": mode, **options},
        }
        for name in ("stdout", "stderr", "outcome"):
            (self.path / f".{name}").write_text("")
        (self.path / "sent").touch()
        code = _server(seed)(ask)
        said = json.loads((self.path / ".outcome").read_text() or "{}")
        return Start(
            code,
            said.get("result"),
            said.get("error"),
            said.get("records", 0),
            said.get("asked", []),
            (self.path / ".stdout").read_text(),
            (self.path / ".stderr").read_text(),
            (self.path / "sent").read_text().splitlines(),
        )


def in_its_order(check: Callable[[Path, Path], None], program: Path, folder: Path) -> None:
    """Check a program whose sleeps say in which order its tools end. A busy machine can mix that
    up, and then the program itself gives something else. So what is wrong is checked once more,
    with sleeps that are longer than that, and is wrong if it is so there too."""
    try:
        check(program, folder)
    except AssertionError:
        slower = folder / "slower" / program.name
        slower.parent.mkdir()
        slept = re.sub(r"time\.sleep\((.+)\)", r"time.sleep(6 * (\1))", program.read_text())
        slower.write_text(slept)
        check(slower, slower.parent)


def goes_on(
    folder: Folder,
    change: Callable[[Folder], None] = lambda folder: None,
    *,
    first: int = 1,
    **start: Any,
) -> Start:
    """Cut the run after each of its steps (from the ``first`` on), change its world, and start it
    again. Returns the run that nothing cut."""
    whole = folder.copy("whole").start(**start)
    assert whole.error is None and whole.exit == 0, whole.stderr
    for step in range(first, whole.records + 1):
        cut = folder.copy(f"cut-{step}")
        assert cut.start(dies_at=step, **start).died
        change(cut)
        again = cut.start(seed=2, **start)
        told = f"cut after step {step}: {again.error}\n{again.stderr}"
        assert (again.result, again.sent) == (whole.result, whole.sent), told
    return whole


@cache
def _server(seed: int) -> Callable[[dict[str, Any]], int]:
    process = subprocess.Popen(
        [sys.executable, __file__],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env={
            **os.environ,
            "PYTHONHASHSEED": str(seed),
            "OBJC_DISABLE_INITIALIZE_FORK_SAFETY": "YES",
        },
    )

    def start(ask: dict[str, Any]) -> int:
        assert process.stdin is not None and process.stdout is not None
        process.stdin.write(json.dumps(ask) + "\n")
        process.stdin.flush()
        return int(process.stdout.readline())

    return start


# In the server -----------------------------------------------------------------------------------


def _serve() -> None:
    for name in _modules_of_a_start():
        with suppress(ImportError):
            import_module(name)
    for line in sys.stdin:
        child = os.fork()
        if child == 0:
            _start(json.loads(line))
        print(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]), flush=True)


def _modules_of_a_start() -> list[str]:
    """What a start imports. The server imports that once, and runs nothing itself: a process
    must have no threads when it forks."""
    with tempfile.TemporaryDirectory() as folder:
        found = Path(folder, "modules")
        child = os.fork()
        if child == 0:
            import kedi_durable

            os.chdir(folder)
            _answers("programs", [])
            _answers("starts", [])
            Path("program.kedi").write_text("[x] << hello\n[y] = `str(x)`\n= <y>\n")
            for mode in ("direct", "agent"):
                kedi_durable.run("program.kedi", run_id=mode, mode=mode)
            found.write_text("\n".join(sys.modules))
            os._exit(0)
        os.waitpid(child, 0)
        return found.read_text().split()


def _start(ask: dict[str, Any]) -> None:
    signal.alarm(60)  # one that hangs ends as a failure of its test
    os.chdir(ask["folder"])
    sys.path.insert(0, ask["folder"])  # as `python -m kedi` has it
    os.environ.update(ask["env"])
    for number, name in enumerate(("/dev/null", ".stdout", ".stderr")):
        os.dup2(os.open(name, os.O_RDWR | os.O_APPEND), number)
    sys.stdin = open(0, closefd=False)  # noqa: SIM115 - the process ends with it
    sys.stdout = open(1, "w", closefd=False, buffering=1)  # noqa: SIM115
    sys.stderr = open(2, "w", closefd=False, buffering=1)  # noqa: SIM115

    import kedi_durable
    from kedi_durable import order

    order.LIMIT = 1.0  # how long a step waits for one that does not come any more

    said: dict[str, Any] = {"asked": _answers(ask["script"], ask["fails"]), "records": 0}
    _count_records(said, ask["dies_at"])
    try:
        said["result"] = str(
            kedi_durable.run("program.kedi", run_id="run", **ask["options"]).result
        )
    except BaseException as error:  # noqa: BLE001 - told to the test
        said["error"] = f"{type(error).__name__}: {error}"
    Path(".outcome").write_text(json.dumps(said))
    os._exit(0)


def _count_records(said: dict[str, Any], dies_at: int | None) -> None:
    from kedi_durable import store

    put, ended, here = store.Journal.put_unit, count(1), threading.local()

    class Written(Future[Any]):
        """Dies when the record is there, before anybody is told so. It knows that from its start:
        the writer can be done with the record before ``put_unit`` has returned."""

        def __init__(self) -> None:
            super().__init__()
            self.dies = getattr(here, "dies", False)

        def set_result(self, result: Any) -> None:
            if self.dies:
                os._exit(DIED)
            super().set_result(result)

    def put_unit(
        self: store.Journal, run_id: str, key: str, unit: store.RecordedUnit, *rest: Any, **how: Any
    ) -> Any:
        if unit.status != "started":
            said["records"] = number = next(ended)
            here.dies = number == dies_at
        try:
            return put(self, run_id, key, unit, *rest, **how)
        finally:
            here.dies = False

    setattr(store, "Future", Written)
    setattr(store.Journal, "put_unit", put_unit)


def _answers(script: str, fails: list[str]) -> list[str]:
    """Kedi's model is the scripted one. Returns the list that gets the prompts."""
    from kedi import app
    from kedi.agent_adapter.adapters.pydantic.adapter import PydanticAdapter
    from pydantic_ai.exceptions import ModelHTTPError
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel

    if script == "programs":
        from test_programs import Script

        model = Script()
        adapter = PydanticAdapter(FunctionModel(model), name="scripted")
        app._build_runtime_adapter = lambda *_, **__: adapter
        return model.answered

    asked: list[str] = []

    def answer(messages: list[Any], info: AgentInfo) -> ModelResponse:
        prompts = [p for m in messages for p in m.parts if p.part_kind == "user-prompt"]
        texts = [p.content for p in prompts if isinstance(p.content, str)]
        # (What a capability tells the model comes after the program's own prompt.)
        prompt = " ".join([t for t in texts if not t.startswith("<system>")][-1].split())
        asked.append(prompt)
        if any(text in prompt for text in fails):
            raise ModelHTTPError(500, "scripted", f"no answer to {prompt!r}")
        returned = [p for p in messages[-1].parts if p.part_kind == "tool-return"]
        calls = re.findall(r"CALL (\w+) (\{.*?\})(?!\")", prompt)
        if calls and not returned:
            return ModelResponse(
                parts=[
                    ToolCallPart(name, json.loads(args), f"{len(asked)}-{number}")
                    for number, (name, args) in enumerate(calls)
                ]
            )
        told = " ".join(str(part.content) for part in returned) or prompt
        return ModelResponse(parts=[TextPart(f"ok: {told}")])

    adapter = PydanticAdapter(FunctionModel(answer), name="scripted", request_retries=0)
    app._build_runtime_adapter = lambda *_, **__: adapter
    return asked


if __name__ == "__main__":
    _serve()
