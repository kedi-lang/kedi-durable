"""A stdio ACP agent for the crash tests: it echoes a prompt and logs it as an effect the tests
count. Asked to (``CRASH`` is ``acp_fruit`` and the prompt names a fruit), it cuts the power of
the run that asked, before it answers: it kills its parent.

    python acp_agent.py <events file>

``PHASE`` and ``CRASH`` come from the environment, which the run hands down: the command is the
same on every attempt, as it names the turn.
"""

import json
import os
import signal
import sys

EVENTS = sys.argv[1]
PHASE, CRASH = os.environ.get("PHASE", "run"), os.environ.get("CRASH", "none")


def send(message: dict) -> None:
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


sessions = 0
for line in sys.stdin:
    request = json.loads(line)
    request_id, params = request.get("id"), request.get("params") or {}
    match request.get("method"):
        case "initialize":
            send({"jsonrpc": "2.0", "id": request_id, "result": {"protocolVersion": 1}})
        case "session/new":
            sessions += 1
            result = {"sessionId": f"session-{sessions}"}
            send({"jsonrpc": "2.0", "id": request_id, "result": result})
        case "session/prompt":
            text = params["prompt"][0]["text"]
            with open(EVENTS, "a") as stream:
                event = {"phase": PHASE, "kind": "effect", "tool": "acp", "prompt": text[:20]}
                stream.write(json.dumps(event) + "\n")
            if CRASH == "acp_fruit" and "fruit" in text:
                os.kill(os.getppid(), signal.SIGKILL)
                break
            update = {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": f"echo:{text}"},
            }
            params = {"sessionId": params["sessionId"], "update": update}
            send({"jsonrpc": "2.0", "method": "session/update", "params": params})
            send({"jsonrpc": "2.0", "id": request_id, "result": {"stopReason": "end_turn"}})
        case "session/close":
            send({"jsonrpc": "2.0", "id": request_id, "result": {}})
        case method:
            error = {"code": -32601, "message": f"unknown method {method}"}
            send({"jsonrpc": "2.0", "id": request_id, "error": error})
