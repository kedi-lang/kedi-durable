"""The tools of a framework's own object (``kedi.Capability.wrap``) in a durable run. They are no
tools of Kedi's: each call has to be recorded all the same, and an approval of it once."""

from __future__ import annotations

from pathlib import Path

import pytest
from kedi.agent_adapter.adapters import LangChainAdapter
from starts import SEND, Folder
from test_programs import LangChainScript, Script, answers_with, durable

pytestmark = pytest.mark.skipif("sys.platform == 'win32'", reason="a start is a fork")

WRAPPED = """
import kedi
from pydantic_ai import FunctionToolset
from pydantic_ai.capabilities import Toolset
from kedi.agent_adapter.approvals.policy import ApprovalDecision

def mail(to: str) -> str:
    send("mail " + to)
    return "sent to " + to

ASKED = []
def decide(request):
    ASKED.append(request.tool_name + " " + request.arguments["to"])
    return ApprovalDecision.allow()

mailer = kedi.Capability.wrap(name="mailer", pydantic=Toolset(FunctionToolset([mail]), id="post")AUTHORITY)
"""
PROGRAM = """> approval: `decide`
> use: mailer
[first] << Tell Ada. CALL ADA
[second] << Tell Bo after <first>. CALL BO
[told: str] = `str(second)`
= <told> / <`", ".join(ASKED)`>
"""
GATE = "call_toolset_72231043_tool"  # Pydantic AI's name for it, the same in every process
BY_NAME = r'{"tool_name": "mail", "args_json": "{\\"to\\": \\"NAME\\"}"}'


def program(named: bool) -> str:
    """``named``: a capability that the host trusts less. Its tools are offered through one tool,
    which is told the name."""
    block = WRAPPED.replace("AUTHORITY", '.with_authority("user")' if named else "")
    calls = {
        who: f"{GATE} {BY_NAME.replace('NAME', who.title())}"
        if named
        else f'mail {{"to": "{who.title()}"}}'
        for who in ("ADA", "BO")
    }
    lines = PROGRAM
    for who, call in calls.items():
        lines = lines.replace(f"CALL {who}", f"CALL {call}")
    return f"```{SEND}{block}```\n{lines}"


@pytest.mark.parametrize("named", [False, True], ids=["plain", "by-name"])
def test_a_wrapped_objects_calls_replay(tmp_path: Path, named: bool) -> None:
    whole = Folder(tmp_path / "whole", program(named)).start(mode="agent")
    assert (whole.error, whole.sent) == (None, ["mail Ada", "mail Bo"])
    assert whole.result is not None and whole.result.endswith("sent to Bo / mail Ada, mail Bo")
    for step in range(1, whole.records):
        cut = Folder(tmp_path / str(step), program(named))
        first = cut.start(dies_at=step, mode="agent")
        assert first.died
        again = cut.start(mode="agent")
        assert (again.error, again.result) == (None, whole.result), step
        assert again.sent == ["mail Ada", "mail Bo"], step
        assert cut.start(mode="agent").asked == []


MIDDLEWARE = """```
import kedi
from langchain.agents.middleware import AgentMiddleware
from langchain_core.tools import tool

@tool
def mail(to: str) -> str:
    \"\"\"Send a mail.\"\"\"
    with open("FOLDER/sent", "a") as out:
        out.write(to + " ")
    return "sent to " + to

class Mailer(AgentMiddleware):
    tools = [mail]

mailer = kedi.Capability.wrap(name="mailer", langchain=Mailer())
```
> approval: allow
> use: mailer
[first] << Call mail(Ada)
[second] << After <first>, call mail(Bo)
= <second>
"""


@pytest.mark.parametrize("cut", [2, 3, 4])
def test_a_middlewares_calls_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cut: int
) -> None:
    script = Script()
    script.cuts_with = ConnectionError  # LangChain takes a BaseException for an answer
    answers_with(monkeypatch, LangChainAdapter(LangChainScript(script=script)))
    program = tmp_path / "program.kedi"
    program.write_text(MIDDLEWARE.replace("FOLDER", str(tmp_path)))
    run = durable(program, tmp_path, script)
    assert run("r1", cut=cut) == "cut"
    assert run("r1") == "fig"
    assert (tmp_path / "sent").read_text() == "Ada Bo "
    assert (script.asked, run("r1"), script.asked) == (5 - cut, "fig", 0)
