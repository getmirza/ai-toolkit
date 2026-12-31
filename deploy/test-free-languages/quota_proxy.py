"""
Test only: SaaS as it is, except that the listed users have no credit.

Lets an owner with credit walk the "no credit" path on the test bot.
``ZERO_CREDIT_USERS`` is a comma-separated list of user ids. Creating the file
``/tmp/off`` in the container gives the real balance back.
"""

import os
from pathlib import Path

import httpx
from fastapi import FastAPI, Request, Response

ZERO = {u for u in os.environ["ZERO_CREDIT_USERS"].split(",") if u}
DROP = {"content-length", "content-encoding", "transfer-encoding", "connection", "host"}
app = FastAPI()
client = httpx.AsyncClient(base_url=os.environ["SAAS_ORIGIN"], timeout=60)


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
async def forward(path: str, request: Request) -> Response:
    """Pass the request on; zero the balance fields of a listed user."""
    headers = {k: v for k, v in request.headers.items() if k.lower() not in DROP}
    reply = await client.request(
        request.method, f"/{path}", params=request.query_params,
        content=await request.body(), headers=headers,
    )  # fmt: skip
    keep = {k: v for k, v in reply.headers.items() if k.lower() not in DROP}
    listed = request.query_params.get("user_id") in ZERO and not Path("/tmp/off").exists()
    if listed and path.endswith("/enrollments/quotas") and reply.is_success:
        body = reply.json()
        for key in ("available", "quota", "leftover", "remaining_headroom"):
            if key in body:
                body[key] = 0
        keep.pop("content-type", None)
        return Response(httpx.Response(200, json=body).content, 200, keep, "application/json")
    return Response(reply.content, reply.status_code, keep)
