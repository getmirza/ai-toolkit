from datetime import UTC, datetime, timedelta

from apps.dictation.intelligence import analyze

NOW = datetime(2026, 12, 21, 12, tzinfo=UTC)


def row(i=0, age=0, **kw):
    return dict(
        created_at=NOW - timedelta(days=age, seconds=1),
        session_id=str(i),
        kind="typing",
        **kw,
    )


def test_missing_is_not_perfect():
    data = analyze([], NOW, 7)
    assert data["gaps"] and data["current"]["quality"] is None
    assert data["current"]["swipe_success"] is None


def test_manual_preference_and_correlation():
    data = analyze([row(typed_chars=10, deleted_chars=1), row(typed_chars=4)], NOW, 7)
    assert data["current"]["effort"] == 15
    assert data["current"]["sessions"] == 1
    assert not data["issues"]
    assert data["current"]["friction"] == 0


def test_comparison():
    rows = [
        row(i, auto_applied=1, auto_reversed=int(i < 20), app_version="2")
        for i in range(50)
    ]
    rows.extend(row(i, auto_applied=1, app_version="1") for i in range(50))
    data = analyze(rows, NOW, 7, app_version="2", baseline_version="1")
    assert data["current"]["auto_reversal"] == 40
    assert data["issues"][0]["status"] == "new"
    assert data["issues"][0]["sessions"] == 20
    assert data["previous"]["auto_reversal"] == 0


def test_prior_and_unknown():
    data = analyze(
        [
            row(age=8, swipe_attempts=1, swipe_inserted=1, swipe_unknown=1),
            row(swipe_attempts=1, swipe_inserted=1, swipe_accepted=1),
        ],
        NOW,
        7,
    )
    assert data["previous"]["coverage"] == 0
    assert data["current"]["swipe_success"] == 100
    assert data["trend"][-1]["sessions"] == 1


def test_unpaired_and_inconsistent():
    data = analyze(
        [
            row(voice_manual=1, auto_applied=1, auto_reversed=2),
            row(1) | {"kind": "voice"},
        ],
        NOW,
        7,
    )
    assert data["current"]["voice_fallback"] == 0
    assert data["current"]["auto_reversal"] is None
    assert any("متناظر" in gap for gap in data["gaps"])


async def test_reports_and_dashboard(monkeypatch):
    import asyncio
    import json
    import os
    from pathlib import Path
    from uuid import uuid4

    import httpx
    import pytest
    from pymongo import AsyncMongoClient

    from apps.dictation import quality_reports, quality_store
    from server.config import Settings
    from tests.unit.test_dictation_quality import _app, _product_pair

    port = os.getenv("QUALITY_TEST_MONGO_PORT")
    if not port:
        pytest.skip("requires a disposable loopback MongoDB")
    mongo = AsyncMongoClient("127.0.0.1", int(port), serverSelectionTimeoutMS=3000)
    db = mongo["test_quality_" + uuid4().hex]

    async def collection():
        return db.windows

    monkeypatch.setattr(quality_store, "collection", collection)
    monkeypatch.setattr(Settings, "quality_telemetry_enabled", True)
    app = _app("fixture")
    app.include_router(quality_reports.router)
    fixture = os.getenv("QUALITY_ANDROID_BATCH")
    items = (
        json.loads(await asyncio.to_thread(Path(fixture).read_text))["items"]
        if fixture
        else _product_pair()
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            for _ in range(2):
                response = await client.post(
                    "/dictation/quality", json={"items": items}
                )
                assert response.status_code == 204, response.text
            assert await db.windows.count_documents({}) == len(items)
            tomorrow = datetime.now(UTC) + timedelta(days=1)
            for _ in range(2):
                await quality_reports.generate_reports(tomorrow)
            app.dependency_overrides[quality_reports.READ] = lambda: None
            response = await client.get("/dictation/quality/intelligence")
            assert response.status_code == 200
            data = response.json()
            assert data["current"]["windows"] == len(items)
            assert data["current"]["sessions"] == len({
                item["session_id"] for item in items
            })
            assert "session_id" not in response.text
            assert len(data["reports"]) == 2
            assert (
                next(r for r in data["reports"] if r["days"] == 1)["current"]
                == data["current"]
            )
            assert data["issues"]
            output = os.getenv("QUALITY_TEST_RESPONSE")
            if output:
                await asyncio.to_thread(Path(output).write_text, response.text)
            # Use two synthetic stable cohorts to check numeric release ordering.
            await db.windows.delete_many({})
            await db.windows.insert_many([
                {
                    "session_id": str(i),
                    "app_version": version,
                    "created_at": datetime.now(UTC),
                    "kind": "typing",
                    "auto_applied": 1,
                    "auto_reversed": int(version == "1.10" and i < 20),
                }
                for version in ("1.9", "1.10", "1.11-alpha")
                for i in range(50)
            ])
            release = await quality_reports._release(db.windows, tomorrow, 7)
            assert release["version"] == "1.10"
            assert release["baseline"] == "1.9"
            assert release["issues"][0]["status"] == "new"
    finally:
        await mongo.drop_database(db.name)
        await mongo.close()


async def test_android_http(monkeypatch):
    """Run the actual Android counter and queue against an isolated loopback API."""
    import asyncio
    import os
    import socket
    from uuid import uuid4

    import httpx
    import pytest
    import uvicorn
    from pymongo import AsyncMongoClient

    from apps.dictation import quality_reports, quality_store
    from server.config import Settings
    from tests.unit.test_dictation_quality import _app

    root = os.getenv("QUALITY_ANDROID_ROOT")
    port = os.getenv("QUALITY_TEST_MONGO_PORT")
    if not root or not port:
        pytest.skip("requires Android source tree and disposable Mongo")
    async with AsyncMongoClient("127.0.0.1", int(port), timeoutMS=5000) as mongo:
        db = mongo["test_wire_" + uuid4().hex]

        async def collection():
            return db.windows

        monkeypatch.setattr(quality_store, "collection", collection)
        monkeypatch.setattr(Settings, "quality_telemetry_enabled", True)
        app = _app("fixture")
        app.include_router(quality_reports.router)
        app.dependency_overrides[quality_reports.READ] = lambda: None
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            wire_port = str(sock.getsockname()[1])
            server = uvicorn.Server(
                uvicorn.Config(app, log_config=None, access_log=False, lifespan="off")
            )
            task = asyncio.create_task(server.serve(sockets=[sock]))
            try:
                async with asyncio.timeout(5):
                    while not server.started:  # ruff: ignore[async-busy-wait] - uvicorn exposes a flag
                        await asyncio.sleep(0.01)
                proc = await asyncio.create_subprocess_exec(
                    "./gradlew",
                    ":dictation:testDebugUnitTest",
                    "--tests",
                    "app.getmirza.qalam.QualityWireTest",
                    "--rerun",
                    "--max-workers=2",
                    cwd=root,
                    env={**os.environ, "QUALITY_WIRE_PORT": wire_port},
                )
                try:
                    assert await asyncio.wait_for(proc.wait(), timeout=420) == 0
                finally:
                    if proc.returncode is None:
                        proc.terminate()
                        await proc.wait()
                async with httpx.AsyncClient(trust_env=False) as client:
                    result = await client.get(
                        f"http://127.0.0.1:{wire_port}/dictation/quality/intelligence"
                    )
                    assert result.status_code == 200
                    data = result.json()
                    assert data["current"]["sessions"] == 1
                    assert data["current"]["windows"] == 2
                    assert data["current"]["effort"] == 4
                    assert data["current"]["work_ms"] == 500
                    assert data["current"]["action_count"] == 3
                    assert data["current"]["switches"] == 1
                    assert data["current"]["action_score"] == 3
                    assert [a["kind"] for a in data["recent_actions"]] == [
                        "auto_undo",
                        "auto_apply",
                        "switch",
                    ]
                    assert data["options"]["model"] == ["Pixel 8"]
                    assert data["options"]["network_type"] == ["wifi"]
                    assert data["current"]["auto_reversal"] == 100
                    assert data["current"]["voice_fallback"] == 100
                    assert {i["code"] for i in data["issues"]} >= {
                        "voice_failed",
                        "auto_reversed",
                        "voice_manual",
                    }
            finally:
                server.should_exit = True
                await task
                await mongo.drop_database(db.name)


def test_action_evidence():
    actions = [
        {"kind": "delete_word", "source": "swipe", "target": "manual", "at_ms": 200},
        {"kind": "switch", "source": "manual", "target": "voice", "at_ms": 500},
        {"kind": "auto_undo", "source": "auto", "target": "manual", "at_ms": 800},
    ]
    rows = [
        row(
            actions=actions,
            work_ms=800,
            typed_chars=20,
            deleted_chars=10,
            active_ms=200,
            model="SM-A52",
            network_type="wifi",
        ),
        row(2),
    ]
    data = analyze(rows, NOW, 7, model="SM-A52", network_type="wifi")
    m = data["current"]
    assert m["action_count"] == 3 and m["switches"] == 1 and m["backspaces"] == 1
    assert m["deletes_per_100"] == 5
    assert m["corrections"] == 1 and m["action_score"] == 5
    assert m["work_ms"] == 800 and m["active_ms"] == 200
    assert data["action_groups"][0]["kind"] == "auto_undo"
    assert {a["ordinal"] for a in data["recent_actions"]} == {1, 2, 3}
    assert all(
        not {"session_id", "model", "network_type"}.intersection(a)
        for a in data["recent_actions"]
    )
    assert analyze([row()], NOW, 7)["current"]["backspaces"] is None
    assert analyze([row(actions=[], work_ms=0)], NOW, 7)["current"]["backspaces"] == 0


def test_action_sample_bound():
    action = {"kind": "delete", "source": "manual", "target": "manual", "at_ms": 0}
    data = analyze(
        [row(i, actions=[action] * 128, work_ms=0) for i in range(3)], NOW, 7
    )
    assert len(data["recent_actions"]) == 50
    assert data["action_groups"][0]["count"] == 384
    assert data["action_groups"][0]["sessions"] == 3


def test_golden_goal_counts_actual_transitions_without_claiming_failure():
    actions = [
        {"kind": "switch", "source": "voice", "target": "manual", "at_ms": 100},
        {"kind": "switch", "source": "manual", "target": "voice", "at_ms": 200},
        {"kind": "delete_word", "source": "suggest", "target": "manual", "at_ms": 300},
        {"kind": "auto_undo", "source": "auto", "target": "manual", "at_ms": 400},
    ]
    data = analyze(
        [row(actions=actions, work_ms=400, auto_applied=1, auto_reversed=1)], NOW, 7
    )
    assert data["current"]["voice_returns"] == 1
    assert data["current"]["backspaces"] == 1
    assert data["current"]["auto_undos"] == 1
    assert data["current"]["voice_fallback"] is None
    assert data["action_groups"][0]["kind"] == "auto_undo"
    assert analyze([row()], NOW, 7)["current"]["voice_returns"] is None
