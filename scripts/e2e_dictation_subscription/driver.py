"""
The scenarios of the end-to-end run (see ``../e2e_dictation_subscription.sh``).

Runs inside the test network. It talks to ai-toolkit over its real WebSocket,
to saas over its real HTTP API, and reads the disposable MongoDB only to show
what saas stored. Nothing at the saas boundary is faked.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import uuid
from decimal import Decimal

import httpx
import websockets
from pymongo import MongoClient

SAAS = os.environ["E2E_SAAS_URL"].rstrip("/")
TOOLKIT_WS = os.environ["E2E_TOOLKIT_WS"]
# A second toolkit that never waits for saas at the start of a dictation.
TOOLKIT_SLOW_WS = os.getenv("E2E_TOOLKIT_SLOW_WS", "")
MONGO = os.environ["E2E_MONGO_URI"]
TENANT = os.getenv("E2E_TENANT", "e2e-tenant")
STATE = os.getenv("E2E_STATE", "/state/e2e.json")
ADMIN = "svc:e2e-admin:manage:finance/*/*"
SECONDS = "dictation_seconds"
# The toolkit's default live price: 1 coin a minute with a 1.2 markup.
PER_SECOND = Decimal("1.2") / 60
RUN = uuid.uuid4().hex[:6]
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, evidence: str) -> None:
    RESULTS.append((name, bool(ok), evidence))
    print(f"{'PASS' if ok else 'FAIL'}  {name}\n      {evidence}", flush=True)


def close(a: object, b: object, tolerance: float = 0.01) -> bool:
    return abs(float(a) - float(b)) <= tolerance


# ------------------------------------------------------------------- saas


def saas(method: str, path: str, key: str = ADMIN, **kwargs: object) -> httpx.Response:
    return httpx.request(
        method, f"{SAAS}{path}", headers={"x-api-key": key}, timeout=30, **kwargs
    )


def saas_db() -> object:
    client = MongoClient(MONGO)
    for name in client.list_database_names():
        if "Enrollment" in client[name].list_collection_names():
            return client[name]
    raise RuntimeError("the saas database was not found")


def give(user: str, asset: str, quota: float) -> None:
    response = saas(
        "POST",
        "/enrollments",
        json={"user_id": user, "bundles": [{"asset": asset, "quota": quota}]},
    )
    response.raise_for_status()


def usages(user: str, asset: str) -> list[dict]:
    rows = saas_db()["Usage"].find({"user_id": user, "asset": asset}).sort("created_at")
    return [{**row, "amount": Decimal(str(row["amount"]))} for row in rows]


def spent(user: str, asset: str) -> Decimal:
    return sum((row["amount"] for row in usages(user, asset)), Decimal(0))


def sessions(user: str) -> list[dict]:
    return list(saas_db()["MeteredSession"].find({"user_id": user}).sort("created_at"))


def setup_tenant() -> None:
    """A prepaid tenant: 2 dictation sessions at once, a 5 s minimum."""
    give(f"setup-{RUN}", "coin", 1)  # makes the saas database
    database = saas_db()
    database["Configuration"].update_one(
        {"tenant_id": TENANT},
        {
            "$set": {
                "billing_mode": "prepaid",
                "metered_assets": {
                    SECONDS: {
                        "max_sessions": 2,
                        "min_cap_units": 5,
                        "max_session_parts": 4,
                        "max_usage_parts": 2,
                    }
                },
                "borrowable_assets": ["coin"],
                "is_deleted": False,
            },
            "$setOnInsert": {"uid": str(uuid.uuid4()), "tenant_id": TENANT},
        },
        upsert=True,
    )


# ---------------------------------------------------------------- toolkit


async def toolkit_database() -> None:
    """
    Open the toolkit's own database in this process.

    The file charges below run the toolkit's metering code here (the batch
    provider is not part of the run). It reads the toolkit's attempt ledger,
    the same one the running toolkit writes.
    """
    from beanie import init_beanie

    from apps.transcribe.models import TranscribeTask

    try:
        from pymongo import AsyncMongoClient as Client
    except ImportError:  # an older driver
        from motor.motor_asyncio import AsyncIOMotorClient as Client

    database = Client(MONGO)[os.getenv("PROJECT_NAME", "ai")]
    await init_beanie(database=database, document_models=[TranscribeTask])


class Dictation:
    """One realtime session of the toolkit, as an app drives it."""

    def __init__(self, user: str, *, url: str = "", **config: object) -> None:
        self.user = user
        self.url = url or TOOLKIT_WS
        self.config = {
            "audio_format": "pcm_s16le",
            "sample_rate": 16000,
            "num_channels": 1,
            "save_audio": False,
            **config,
        }
        self.messages: list[dict] = []
        self.close_code: int | None = None
        self.socket: object = None
        self._reader: asyncio.Task | None = None

    async def open(self) -> Dictation:
        self.socket = await websockets.connect(
            f"{self.url}?api_key=user:{self.user}", max_size=None
        )
        await self.socket.send(json.dumps(self.config))
        self._reader = asyncio.create_task(self._read())
        return self

    async def _read(self) -> None:
        try:
            async for raw in self.socket:
                self.messages.append(json.loads(raw))
        except websockets.ConnectionClosed:
            pass
        self.close_code = self.socket.close_code

    async def audio(self, seconds: float) -> Dictation:
        """Send ``seconds`` of silence (16 kHz, 16-bit, mono), faster than live."""
        frame = bytes(32000)  # one second
        for _ in range(int(seconds)):
            try:
                await self.socket.send(frame)
            except websockets.ConnectionClosed:
                break  # the server ended the session (a cap)
            await asyncio.sleep(0.005)
        return self

    async def first(self, kind: str, wait: float = 10) -> dict | None:
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            for message in self.messages:
                if message.get("type") == kind:
                    return message
            await asyncio.sleep(0.05)
        return None

    async def end(self, wait: float = 30) -> Dictation:
        try:
            await self.socket.send(json.dumps({"type": "end"}))
        except websockets.ConnectionClosed:
            pass
        await asyncio.wait_for(self._reader, wait)
        return self

    def of(self, kind: str) -> list[dict]:
        return [m for m in self.messages if m.get("type") == kind]


async def dictate(
    user: str, seconds: float, *, url: str = "", **config: object
) -> Dictation:
    session = await Dictation(user, url=url, **config).open()
    await session.audio(seconds)
    return await session.end()


async def settled(user: str, count: int, wait: float = 20) -> list[dict]:
    """Wait until saas has settled ``count`` sessions of the user."""
    deadline = time.monotonic() + wait
    while True:
        rows = sessions(user)
        done = [r for r in rows if r.get("status") == "finished"]
        if len(done) >= count or time.monotonic() > deadline:
            return rows
        await asyncio.sleep(0.5)


async def coin_usages(user: str, count: int, wait: float = 20) -> list[dict]:
    deadline = time.monotonic() + wait
    while True:
        rows = usages(user, "coin")
        if len(rows) >= count or time.monotonic() > deadline:
            return rows
        await asyncio.sleep(0.5)


# -------------------------------------------------------------- scenarios


async def scenario_a() -> None:
    user = f"a-{RUN}"
    give(user, "coin", 100)
    session = await dictate(user, 10)
    rows = await coin_usages(user, 1)
    expected = {
        "service",
        "provider",
        "model",
        "realtime",
        "task_uid",
        "audio_duration_seconds",
    }
    ok = (
        len(session.of("finished")) == 1
        and not session.of("session")
        and len(rows) == 1
        and close(rows[0]["amount"], 10 * PER_SECOND)
        and str(rows[0].get("idempotency_key", "")).startswith("ai-toolkit:transcribe:")
        and set(rows[0].get("meta_data") or {}) == expected
        and not sessions(user)
    )
    row = rows[0] if rows else {}
    check(
        "a. coin user, no purpose: the usage is as before",
        ok,
        f"coin usages={len(rows)} amount={row.get('amount')} "
        f"key={row.get('idempotency_key')} meta_keys={sorted(row.get('meta_data') or {})} "
        f"saas_sessions={len(sessions(user))} session_messages={len(session.of('session'))}",
    )


async def scenario_b_d_e() -> None:
    user, attempt = f"b-{RUN}", f"attempt-{RUN}"
    give(user, SECONDS, 600)
    give(user, "coin", 100)

    session = await dictate(user, 120, purpose="dictation", attempt_id=attempt)
    rows = await settled(user, 1)
    drawn = spent(user, SECONDS)
    message = (session.of("session") or [{}])[0]
    check(
        "b. 600 s enrollment: a 120 s dictation draws 120 s",
        message.get("billing") == "subscription"
        and message.get("seconds_left") == 600
        and len(session.of("finished")) == 1
        and close(drawn, 120)
        and spent(user, "coin") == 0,
        f"session_message={message} seconds_drawn={drawn} "
        f"coins={spent(user, 'coin')} saas_status={[r.get('status') for r in rows]} "
        f"saas_billing={[r.get('billing') for r in rows]}",
    )

    retry = await dictate(user, 120, purpose="dictation", attempt_id=attempt)
    rows = await settled(user, 2)
    drawn = spent(user, SECONDS)
    check(
        "d. retry of the same attempt replaying the audio: no extra draw",
        len(retry.of("finished")) == 1
        and close(drawn, 120)
        and len(usages(user, SECONDS)) == 1
        and spent(user, "coin") == 0,
        f"seconds_drawn_total={drawn} seconds_usages={len(usages(user, SECONDS))} "
        f"coins={spent(user, 'coin')} "
        f"second_session_drawn={rows[-1].get('asset_units_drawn')} "
        f"covered={rows[-1].get('covered_units')}",
    )

    # The file of the same dictation, 150 s, charged by the toolkit's own
    # metering code (the batch provider is not part of this run).
    from utils.billing import finance

    await toolkit_database()
    price = finance.estimate_transcribe_cost(minutes=150 / 60)
    task_uid = f"batch-{uuid.uuid4()}"
    usage = await finance.meter_cost(
        user,
        price,
        meta_data={
            "service": "transcribe",
            "provider": "soniox",
            "task_uid": task_uid,
            "audio_duration_ms": 150_000,
            "transcription_cost": price,
            "attempt_id": attempt,
        },
    )
    coins = usages(user, "coin")
    row = coins[0] if coins else {}
    check(
        "e. batch fallback of the same attempt: coins only for the uncovered part",
        len(coins) == 1
        and close(row["amount"], 30 * PER_SECOND)
        and close(usage.amount, 30 * PER_SECOND)
        and close(spent(user, SECONDS), 120),
        f"file=150 s covered=120 s coin_usage={row.get('amount')} "
        f"(30 s cost {30 * PER_SECOND}) full_price={price:.4f} "
        f"units_paid={(row.get('meta_data') or {}).get('operation_units_paid')} "
        f"key={row.get('idempotency_key')}",
    )


async def scenario_c() -> None:
    user = f"c-{RUN}"
    give(user, SECONDS, 600)
    give(user, "coin", 100)
    live = [await Dictation(user, purpose="dictation").open() for _ in range(3)]
    messages = [await session.first("session") or {} for session in live]
    for session in live:
        await session.audio(5)
    for session in live:
        await session.end()
    await settled(user, 3)
    billings = [m.get("billing") for m in messages]
    coins = await coin_usages(user, 1)
    check(
        "c. a 3rd dictation at the same time goes to coins",
        billings == ["subscription", "subscription", "coin"]
        and messages[2].get("reason") == "session_limit"
        and close(spent(user, SECONDS), 10)
        and len(coins) == 1
        and close(coins[0]["amount"], 5 * PER_SECOND),
        f"session_messages={messages} seconds_drawn={spent(user, SECONDS)} "
        f"coin_usages={[str(c['amount']) for c in coins]} "
        f"saas_billing={[r.get('billing') for r in sessions(user)]}",
    )


async def scenario_f() -> None:
    user = f"f-{RUN}"
    give(user, SECONDS, 20)
    session = await Dictation(user, purpose="dictation").open()
    message = await session.first("session") or {}
    await session.audio(40)
    await session.end()
    await settled(user, 1)
    errors = session.of("error")
    error = errors[0] if errors else {}
    left = saas("GET", f"/enrollments/quotas?asset={SECONDS}&user_id={user}").json()
    check(
        "f. seconds run out with no coins: subscription_exhausted at the cap",
        message.get("billing") == "subscription"
        and error.get("error_code") == "subscription_exhausted"
        and session.close_code == 4402
        and not session.of("finished")
        and close(spent(user, SECONDS), 20)
        and spent(user, "coin") == 0,
        f"session_message={message} error={error.get('error_code')} "
        f"close_code={session.close_code} finished={len(session.of('finished'))} "
        f"seconds_drawn={spent(user, SECONDS)} leftover={left.get('leftover')} "
        f"cap={[r.get('cap_units') for r in sessions(user)]}",
    )


def scope_probe() -> None:
    """Which finance scope does a service need for the calls the toolkit makes?"""
    user = f"p-{RUN}"
    give(user, SECONDS, 60)
    give(user, "coin", 100)
    candidates = {
        "manage:finance/*/*": ["manage:finance/*/*"],
        "create+update+read on finance/saas/*": [
            "create:finance/saas/*",
            "update:finance/saas/*",
            "read:finance/saas/*",
        ],
        "create:finance/saas/usage only": ["create:finance/saas/usage"],
        "no finance scope": ["create:ai/ai-toolkit/*"],
    }
    lines = []
    wildcard_ok = False
    for label, scopes in candidates.items():
        key = f"svc:probe-{uuid.uuid4().hex[:4]}:{','.join(scopes)}"
        operation = f"probe-{uuid.uuid4().hex[:8]}"
        opened = saas(
            "POST",
            "/sessions",
            key,
            json={
                "user_id": user,
                "asset": SECONDS,
                "operation_key": operation,
                "fallback": {
                    "asset": "coin",
                    "unit_price": "0.02",
                    "precheck_units": 60,
                },
            },
        )
        codes = {"open": opened.status_code}
        session_id = (
            opened.json().get("session_id") if opened.status_code < 300 else None
        )
        if session_id:
            codes["heartbeat"] = saas(
                "POST", f"/sessions/{session_id}/heartbeat", key, json={"units_used": 1}
            ).status_code
            codes["finish"] = saas(
                "POST",
                f"/sessions/{session_id}/finish",
                key,
                json={"units_used": 1, "idempotency_key": f"probe-{session_id}"},
            ).status_code
        codes["coverage"] = saas(
            "GET",
            f"/operations/{operation}/coverage?asset={SECONDS}&user_id={user}",
            key,
        ).status_code
        codes["usage_part"] = saas(
            "POST",
            "/usages",
            key,
            json={
                "user_id": user,
                "asset": "coin",
                "amount": "0.01",
                "idempotency_key": f"probe-usage-{uuid.uuid4().hex}",
                "operation_key": operation,
                "operation_asset": SECONDS,
                "units": 1,
            },
        ).status_code
        lines.append(f"{label}: {codes}")
        if label == "manage:finance/*/*":
            wildcard_ok = all(code < 300 for code in codes.values())
    denied = "403" in lines[-1]
    check(
        "scope: what the toolkit's key needs",
        wildcard_ok and denied,
        " | ".join(lines),
    )


# ------------------------------------------- review of the thin client


def state(name: str) -> str:
    return os.path.join(os.path.dirname(STATE), name)


async def wait_file(name: str, wait: float = 180) -> bool:
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if os.path.exists(state(name)):
            return True
        await asyncio.sleep(0.5)
    return False


async def scenario_late_open() -> None:
    """1. saas opens the session after the toolkit stopped waiting for it."""
    user = f"h-{RUN}"
    give(user, SECONDS, 600)
    give(user, "coin", 100)
    session = await dictate(user, 10, url=TOOLKIT_SLOW_WS, purpose="dictation")
    await coin_usages(user, 1)
    deadline = time.monotonic() + 20
    rows: list[dict] = []
    while time.monotonic() < deadline:
        rows = sessions(user)
        if rows and all(r.get("status") == "finished" for r in rows):
            break
        await asyncio.sleep(0.5)
    slots = saas_db()["metered_session_slots"].count_documents({"user_id": user})
    message = (session.of("session") or [{}])[0]
    check(
        "1. a saas session that opens after the timeout is closed at once",
        message.get("reason") == "unavailable"
        and len(rows) == 1
        and rows[0].get("status") == "finished"
        and float(rows[0].get("finish_units") or 0) == 0
        and slots == 0
        and spent(user, SECONDS) == 0
        and close(spent(user, "coin"), 10 * PER_SECOND),
        f"session_message={message} saas_sessions={[(r.get('status'), r.get('finish_units')) for r in rows]} "
        f"slots_held={slots} seconds_drawn={spent(user, SECONDS)} coins={spent(user, 'coin')}",
    )


async def scenario_ledgers() -> None:
    """2. One attempt uses exactly one ledger (cases A and B)."""
    # A: the first link is a coin link of the toolkit (an app without the
    # purpose): the attempt is in the toolkit's ledger and stays there.
    user, attempt = f"la-{RUN}", f"attempt-a-{RUN}"
    give(user, SECONDS, 600)
    give(user, "coin", 100)
    await dictate(user, 20, attempt_id=attempt)
    await coin_usages(user, 1)
    retry = await dictate(user, 20, purpose="dictation", attempt_id=attempt)
    await asyncio.sleep(3)
    message = (retry.of("session") or [{}])[0]
    coverage = saas(
        "GET", f"/operations/{attempt}/coverage?asset={SECONDS}&user_id={user}"
    ).json()
    check(
        "2A. an attempt in the toolkit's ledger stays there (no saas operation)",
        message == {"type": "session", "billing": "coin", "reason": "attempt"}
        and not sessions(user)
        and coverage.get("exists") is False
        and spent(user, SECONDS) == 0
        and len(usages(user, "coin")) == 1
        and close(spent(user, "coin"), 20 * PER_SECOND),
        f"session_message={message} saas_sessions={len(sessions(user))} "
        f"operation_exists={coverage.get('exists')} seconds_drawn={spent(user, SECONDS)} "
        f"coin_usages={[str(u['amount']) for u in usages(user, 'coin')]} (20 s, charged once)",
    )

    # B: saas keeps the operation (the first link drew 30 s). The second link
    # runs on the toolkit's coin path (it does not wait for saas): its charge
    # still goes to saas, as a part of the operation.
    user, attempt = f"lb-{RUN}", f"attempt-b-{RUN}"
    give(user, SECONDS, 30)
    give(user, "coin", 100)
    await dictate(user, 30, purpose="dictation", attempt_id=attempt)
    await settled(user, 1)
    await dictate(
        user, 50, url=TOOLKIT_SLOW_WS, purpose="dictation", attempt_id=attempt
    )
    coins = await coin_usages(user, 1)
    row = coins[0] if coins else {}
    meta = row.get("meta_data") or {}
    check(
        "2B. a coin link of an operation saas keeps is charged by saas",
        len(coins) == 1
        and close(row["amount"], 20 * PER_SECOND)
        and meta.get("operation_key") == attempt
        and close(spent(user, SECONDS), 30),
        f"first link drew {spent(user, SECONDS)} s; second link 50 s on coins: "
        f"coin_usage={row.get('amount')} (20 s cost {20 * PER_SECOND}) "
        f"operation_key_sent={meta.get('operation_key') == attempt} "
        f"units_paid={meta.get('operation_units_paid')} covered={meta.get('operation_units_covered')}",
    )
    with open(state("ledger-c.json"), "w") as handle:
        json.dump({"user": user, "attempt": attempt}, handle)


def _file_meta(attempt: str, task_uid: str) -> dict:
    return {
        "service": "transcribe",
        "provider": "soniox",
        "task_uid": task_uid,
        "audio_duration_ms": 80_000,
        "attempt_id": attempt,
    }


async def scenario_coverage_down() -> None:
    """2C, saas is stopped: the charge fails loudly and no ledger takes it."""
    from utils.billing import finance

    await toolkit_database()
    with open(state("ledger-c.json")) as handle:
        case = json.load(handle)
    task_uid = f"batch-{uuid.uuid4()}"
    case["task_uid"] = task_uid
    before = sum(
        finance.METER_FAILURES.value(reason=r) for r in finance.METER_FAILURE_REASONS
    )
    error = "none"
    try:
        await finance.meter_cost(
            case["user"],
            finance.estimate_transcribe_cost(minutes=80 / 60),
            meta_data=_file_meta(case["attempt"], task_uid),
        )
    except Exception as exc:
        error = type(exc).__name__
    after = sum(
        finance.METER_FAILURES.value(reason=r) for r in finance.METER_FAILURE_REASONS
    )
    case.update({"error": error, "meter_failures": after - before})
    with open(state("ledger-c.json"), "w") as handle:
        json.dump(case, handle)
    print(
        f"2C: saas is down: charge raised {error}, meter failures +{after - before}",
        flush=True,
    )


async def scenario_coverage_up() -> None:
    """2C, saas is back: the same charge goes to saas, once."""
    from utils.billing import finance

    await toolkit_database()
    with open(state("ledger-c.json")) as handle:
        case = json.load(handle)
    user = case["user"]
    before = len(usages(user, "coin"))
    await finance.meter_cost(
        user,
        finance.estimate_transcribe_cost(minutes=80 / 60),
        meta_data=_file_meta(case["attempt"], case["task_uid"]),
    )
    rows = usages(user, "coin")
    row = rows[-1] if rows else {}
    meta = row.get("meta_data") or {}
    # 30 s drawn and 20 s paid in coins before: 30 of the 80 s are new.
    check(
        "2C. a failed coverage question is a meter failure, not a second ledger",
        case["error"] != "none"
        and case["meter_failures"] == 1
        and len(rows) == before + 1
        and meta.get("operation_key") == case["attempt"]
        and close(row["amount"], 30 * PER_SECOND),
        f"saas down: raised {case['error']}, meter_failures +{case['meter_failures']}, "
        f"no usage; saas up: coin_usage={row.get('amount')} (30 new s cost {30 * PER_SECOND}) "
        f"operation_key_sent={meta.get('operation_key') == case['attempt']}",
    )


async def i_run() -> None:
    """3. saas is down when the dictation ends."""
    user = f"i-{RUN}"
    give(user, SECONDS, 600)
    give(user, "coin", 100)
    session = await Dictation(user, purpose="dictation").open()
    await session.first("session")
    started = time.monotonic()
    await session.audio(40)
    beat_after = None
    while time.monotonic() - started < 60:
        rows = sessions(user)
        if rows and float(rows[0].get("units_used") or 0) >= 40:
            beat_after = time.monotonic() - started
            break
        await asyncio.sleep(0.25)
    rows = sessions(user)
    with open(state("i.json"), "w") as handle:
        json.dump(
            {
                "user": user,
                "session": rows[0]["uid"] if rows else None,
                "first_heartbeat_after": beat_after,
            },
            handle,
        )
    print(
        f"3: first heartbeat stored after {beat_after}; waiting for saas to stop",
        flush=True,
    )
    await wait_file("saas-down")
    await session.end(wait=60)
    with open(state("i.json")) as handle:
        case = json.load(handle)
    case["client_finished"] = len(session.of("finished"))
    case["client_errors"] = len(session.of("error"))
    with open(state("i.json"), "w") as handle:
        json.dump(case, handle)
    open(state("ended"), "w").close()
    print("3: the dictation ended while saas was down", flush=True)


def i_check() -> None:
    with open(state("i.json")) as handle:
        case = json.load(handle)
    started = time.monotonic()
    row: dict = {}
    while time.monotonic() - started < 120:
        row = saas_db()["MeteredSession"].find_one({"uid": case["session"]}) or {}
        if row.get("status") == "finished":
            break
        time.sleep(2)
    beat = case.get("first_heartbeat_after")
    check(
        "3. saas down at the finish: the finish is retried until saas is back",
        row.get("status") == "finished"
        and row.get("finished_by") == "client"
        and close(row.get("asset_units_drawn") or 0, 40)
        and case.get("client_finished") == 1
        and case.get("client_errors") == 0
        and beat is not None
        and beat < 15,
        f"first_heartbeat_after={beat and round(beat, 1)}s client_finished={case.get('client_finished')} "
        f"status={row.get('status')} finished_by={row.get('finished_by')} "
        f"asset_units_drawn={row.get('asset_units_drawn')} "
        f"seconds_usage={spent(case['user'], SECONDS)}",
    )


# ------------------------------------------------------------- kill test


async def g_run() -> None:
    """Start a dictation, let one heartbeat pass, then wait to be killed."""
    user = f"g-{RUN}"
    give(user, SECONDS, 600)
    give(user, "coin", 100)
    session = await Dictation(user, purpose="dictation").open()
    await session.first("session")
    await session.audio(50)
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        rows = sessions(user)
        if rows and float(rows[0].get("units_used") or 0) >= 50:
            break
        await asyncio.sleep(1)
    rows = sessions(user)
    with open(STATE, "w") as handle:
        json.dump(
            {
                "user": user,
                "session": rows[0]["uid"] if rows else None,
                "units_at_heartbeat": float(rows[0].get("units_used") or 0)
                if rows
                else 0,
            },
            handle,
        )
    print(
        f"g: heartbeat stored units_used={rows[0].get('units_used') if rows else None}; ready to be killed",
        flush=True,
    )
    await asyncio.sleep(600)  # the script kills the toolkit and stops this


def g_check() -> None:
    with open(STATE) as handle:
        state = json.load(handle)
    user = state["user"]
    started = time.monotonic()
    row: dict = {}
    while time.monotonic() - started < 240:
        row = saas_db()["MeteredSession"].find_one({"uid": state["session"]}) or {}
        if row.get("status") == "finished":
            break
        time.sleep(3)
    check(
        "g. the toolkit is killed mid-session: saas settles it from the last heartbeat",
        row.get("status") == "finished"
        and row.get("finished_by") == "reconciler"
        and close(row.get("asset_units_drawn") or 0, 50)
        and close(spent(user, SECONDS), 50),
        f"units_at_last_heartbeat={state['units_at_heartbeat']} "
        f"status={row.get('status')} finished_by={row.get('finished_by')} "
        f"asset_units_drawn={row.get('asset_units_drawn')} "
        f"seconds_usage={spent(user, SECONDS)} "
        f"settled_after={time.monotonic() - started:.0f}s",
    )


def summary() -> int:
    failed = [name for name, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)} passed, {len(failed)} failed", flush=True)
    return 1 if failed else 0


async def main(phase: str) -> int:
    if phase == "main":
        setup_tenant()
        await scenario_a()
        await scenario_b_d_e()
        await scenario_c()
        await scenario_f()
        scope_probe()
    elif phase == "ledgers":
        await scenario_late_open()
        await scenario_ledgers()
    elif phase == "c-down":
        await scenario_coverage_down()
        return 0
    elif phase == "c-up":
        await scenario_coverage_up()
    elif phase == "i-run":
        await i_run()
        return 0
    elif phase == "i-check":
        i_check()
    elif phase == "g-run":
        await g_run()
    elif phase == "g-check":
        g_check()
    return summary()


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1])))
