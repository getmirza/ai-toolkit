"""
Stand-ins for the two things the end-to-end run does not test.

- **Identity (USSO).** ``POST /api/sso/v1/apikeys/verify`` answers who a key
  is. The key itself says so: ``user:<id>`` is a signed-in person without any
  finance scope; ``svc:<name>:<scope,scope>`` is a service key with those
  scopes. So a run needs no real accounts and no real keys.
- **The realtime provider (Soniox).** ``WS /soniox`` takes the config and the
  audio and reports the audio it "processed" (16 kHz, 16-bit, mono), then a
  final text and ``finished`` when the stream ends.

saas and ai-toolkit themselves run unchanged and talk to each other over real
HTTP.
"""

from __future__ import annotations

import json
import os

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect

TENANT = os.getenv("E2E_TENANT", "e2e-tenant")
BYTES_PER_MS = 32  # pcm_s16le, 16 kHz, mono

app = FastAPI()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "up"}


@app.get("/.well-known/jwks.json")
def jwks() -> dict[str, list]:
    return {"keys": []}


@app.post("/api/sso/v1/apikeys/verify")
def verify(body: dict) -> dict:
    key = str(body.get("api_key") or "")
    kind, _, rest = key.partition(":")
    if kind == "user" and rest:
        return {"sub": rest, "tenant_id": TENANT, "amr": ["password"], "scopes": []}
    if kind == "svc" and rest:
        name, _, scopes = rest.partition(":")
        return {
            "sub": f"key-{name}",
            "tenant_id": TENANT,
            "amr": ["api_key"],
            "claims": {"sub_type": "api_key"},
            "scopes": [scope for scope in scopes.split(",") if scope],
        }
    raise HTTPException(status_code=401, detail="unknown key")


@app.websocket("/soniox")
async def soniox(websocket: WebSocket) -> None:
    await websocket.accept()
    processed_ms = 0.0
    started = False
    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                return
            data = message.get("bytes")
            if data is not None:
                processed_ms += len(data) / BYTES_PER_MS
                await websocket.send_text(
                    json.dumps({
                        "tokens": [{"text": "...", "is_final": False}],
                        "final_audio_proc_ms": 0,
                        "total_audio_proc_ms": processed_ms,
                    })
                )
                continue
            text = message.get("text")
            if text and not started:
                started = True  # the session config
                continue
            if text == "":
                progress = {
                    "final_audio_proc_ms": processed_ms,
                    "total_audio_proc_ms": processed_ms,
                }
                await websocket.send_text(
                    json.dumps({
                        "tokens": [{"text": "e2e text", "is_final": True}],
                        **progress,
                    })
                )
                await websocket.send_text(json.dumps({"finished": True, **progress}))
                await websocket.close()
                return
    except WebSocketDisconnect:
        return
