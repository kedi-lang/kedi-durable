"""A JSON-RPC bridge with a tool of its own, for the crash tests: Kedi runs the program's hooks
and approvals for it inside the turn. Its model is the prompt: "Run one two" runs the tool on
"one", then on "two"; "... twice" makes both calls at the same time; "Name a fruit" names one
(for "Name a slow fruit" it takes its time).
"Call a(1) b(2)" calls the program's tools at the same time.

    python native_bridge.py <events file>

``CRASH`` names where it cuts the power of the run that asked (it kills its parent): ``fruit``,
or ``native_<word>``, after the tool ran on that word. The command is the same on every attempt,
as it names the turn.
"""

import json
import os
import re
import signal
import sys
import threading
import time

EVENTS = sys.argv[1]
PHASE, CRASH = os.environ.get("PHASE", "run"), os.environ.get("CRASH", "none")
_write = threading.Lock()
_waiting: dict[int, tuple[threading.Event, list[dict]]] = {}
_ids = iter(range(1, 1_000_000))


def log(kind: str, **fields: object) -> None:
    with _write, open(EVENTS, "a") as stream:
        stream.write(json.dumps({"phase": PHASE, "kind": kind, **fields}) + "\n")


def cut_power(point: str) -> None:
    if CRASH == point:
        os.kill(os.getppid(), signal.SIGKILL)
        os._exit(17)


def send(message: dict) -> None:
    with _write:
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        sys.stdout.flush()


def ask_kedi(method: str, params: dict) -> dict:
    request_id = next(_ids)
    answered, reply = threading.Event(), []
    _waiting[request_id] = (answered, reply)
    send({"id": request_id, "method": method, "params": params})
    answered.wait(30)
    return reply[0].get("result") or {"decision": "deny"}


def own_tool(params: dict, call_id: str, word: str) -> None:
    """One call of the bridge's tool: the program's hook, its approval, the tool, the hook."""
    call = {"runId": params["runId"], "callId": call_id, "tool": "shell"}
    hook = {**call, "origin": "adapter_native", "arguments": {"word": word}}
    if "pre_tool_use" in params["hooks"]:
        ask_kedi("hook/invoke", {**hook, "event": "pre_tool_use"})
    asked = {**call, "arguments": {"word": word}, "risk": "mutating"}
    if ask_kedi("approval/request", asked)["decision"] == "deny":
        return
    log("effect", tool="shell", word=word)
    cut_power(f"native_{word}")
    if "post_tool_use" in params["hooks"]:
        ask_kedi("hook/invoke", {**hook, "event": "post_tool_use", "result": word})


def kedi_tool(params: dict, call_id: str, name: str, value: str) -> None:
    schema = next(tool["inputSchema"] for tool in params["tools"] if tool["name"] == name)
    call = {"runId": params["runId"], "callId": call_id, "name": name}
    ask_kedi("tool/call", {**call, "arguments": {next(iter(schema["properties"])): value}})


def run(request_id: int, params: dict) -> None:
    prompt = params["user"]
    if made := re.findall(r"(\w+)\((\w+)\)", prompt):
        calls = [
            threading.Thread(target=kedi_tool, args=(params, f"k{i}", *call))
            for i, call in enumerate(made)
        ]
        for call in calls:
            call.start()
        for call in calls:
            call.join()
        send({"id": request_id, "result": {"text": "fig"}})
        return
    log("request", reply="fruit" if "fruit" in prompt else "run")
    if "fruit" in prompt:
        if "slow" in prompt:
            time.sleep(0.5)
        cut_power("fruit")
        send({"id": request_id, "result": {"text": f"fig-{PHASE}"}})
        return
    words = prompt.removeprefix("Run ").split()
    together = "twice" in words
    calls = [
        threading.Thread(target=own_tool, args=(params, f"n{i}", word))
        for i, word in enumerate(word for word in words if word != "twice")
    ]
    for call in calls:
        call.start()
        if not together:
            call.join()
    for call in calls:
        call.join()
    send({"id": request_id, "result": {"text": "ran " + " and ".join(words)}})


for line in sys.stdin:
    message = json.loads(line)
    match message.get("method"):
        case None:
            answered, reply = _waiting.pop(message["id"])
            reply.append(message)
            answered.set()
        case "initialize":
            result = {
                "protocolVersion": 1,
                "backend": {"name": "native", "version": "1"},
                "kind": "agent-harness",
                "capabilities": {"nativeTools": True, "tools": True, "structuredOutput": True},
            }
            send({"id": message["id"], "result": result})
        case "run":
            threading.Thread(target=run, args=(message["id"], message["params"])).start()
        case "shutdown":
            send({"id": message["id"], "result": {}})
            break
