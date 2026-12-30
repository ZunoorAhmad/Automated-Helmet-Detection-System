"""Execute an approved source file through an existing private Kaggle Jupyter session."""

import argparse
import json
import os
from pathlib import Path
import sys
from urllib.parse import parse_qs, quote, urlsplit
from uuid import uuid4

import requests
import websocket


def execute(operation, code):
    response = requests.post(
        "https://api.kaggle.com/v1/common.OperationsService/GetOperation",
        headers={"Authorization": "Bearer " + os.environ["KAGGLE_API_TOKEN"]},
        json={"name": operation},
        timeout=20,
    )
    response.raise_for_status()
    operation_reply = response.json()
    if not operation_reply.get("done") or "response" not in operation_reply:
        raise RuntimeError("Kaggle did not provision the requested interactive session.")
    session = operation_reply["response"]
    token = parse_qs(urlsplit(session["tokenizedJupyterUrl"]).query)["token"][0]
    base = session["jupyterUrl"].rstrip("/")
    headers = {"Authorization": "token " + token}
    response = requests.get(f"{base}/api/kernels", headers=headers, timeout=20)
    response.raise_for_status()
    kernels = response.json()
    if len(kernels) != 1:
        raise RuntimeError(f"Expected one Jupyter kernel, found {len(kernels)}.")
    kernel_id = kernels[0]["id"]
    session_id, message_id = uuid4().hex, uuid4().hex
    endpoint = f"{base.replace('https://', 'wss://', 1)}/api/kernels/{quote(kernel_id)}/channels"
    channel = websocket.create_connection(
        f"{endpoint}?session_id={session_id}", header=headers, timeout=30,
        suppress_origin=True,
    )
    channel.settimeout(600)
    header = {
        "msg_id": message_id, "username": "codex", "session": session_id,
        "msg_type": "execute_request", "version": "5.3",
    }
    try:
        channel.send(json.dumps({
            "header": header, "parent_header": {}, "metadata": {}, "channel": "shell",
            "content": {"code": code, "silent": False, "store_history": False,
                        "user_expressions": {}, "allow_stdin": False, "stop_on_error": True},
        }))
        idle = succeeded = False
        while not (idle and succeeded):
            message = json.loads(channel.recv())
            if message.get("parent_header", {}).get("msg_id") != message_id:
                continue
            kind, content = message["msg_type"], message["content"]
            if kind == "stream":
                print(content["text"], end="", flush=True)
            elif kind == "error":
                print("\n".join(content.get("traceback", [])), flush=True)
            elif kind == "execute_reply":
                if content["status"] != "ok":
                    raise RuntimeError("Kaggle Jupyter execution returned an error.")
                succeeded = True
            elif kind == "status" and content["execution_state"] == "idle":
                idle = True
    finally:
        channel.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation")
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    try:
        execute(args.operation, args.source.read_text(encoding="utf-8-sig"))
    except (requests.RequestException, websocket.WebSocketException) as exc:
        print(f"Kaggle connection failed ({type(exc).__name__}).", file=sys.stderr)
        sys.exit(1)
