"""
Load test for stt-shenava: does a short file wait behind long ones.

Sends ``--long`` copies of a long file at once and, ``--delay`` seconds later,
one short file. Reports each file's total time and the containers' peak CPU
(cores) and memory. Run it on the host against test containers, never
against production:

    python loadtest.py --url http://127.0.0.1:18101 --long-file long.ogg \
        --short-file short.ogg --long 3 --container stt-test-1

With ``--app-path`` (the ai-toolkit ``app`` directory) the files go through
ai-toolkit's own instance selection (``free_engine.get_engine``) over all the
``--url`` values, as production would send them. ``--stop`` stops a
container that many seconds into the run (an instance dying mid-run).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

import httpx

CGROUP = Path("/sys/fs/cgroup/system.slice")


def container_cgroup(name: str) -> Path:
    """Return the cgroup directory of a running container."""
    cid = subprocess.run(
        ["docker", "inspect", "-f", "{{.Id}}", name],
        check=True, capture_output=True, text=True,
    ).stdout.strip()  # fmt: skip
    return CGROUP / f"docker-{cid}.scope"


def cpu_usec(path: Path) -> int:
    """Return the cgroup's total CPU time in microseconds (0 when gone)."""
    try:
        for line in (path / "cpu.stat").read_text().splitlines():
            key, value = line.split()
            if key == "usage_usec":
                return int(value)
    except OSError:
        pass
    return 0


def memory_peak(path: Path) -> int:
    """Return the cgroup's peak memory in bytes (0 when gone)."""
    try:
        return int((path / "memory.peak").read_text())
    except (OSError, ValueError):
        return 0


async def sample_cpu(
    paths: dict[str, Path], stop: asyncio.Event, peaks: dict[str, float]
) -> None:
    """Record each container's highest CPU use (cores, 1 s windows)."""
    last = {name: (cpu_usec(path), time.monotonic()) for name, path in paths.items()}
    while not stop.is_set():
        await asyncio.sleep(1.0)
        for name, path in paths.items():
            usec, now = cpu_usec(path), time.monotonic()
            prev_usec, prev = last[name]
            if usec and prev_usec:
                cores = (usec - prev_usec) / 1e6 / (now - prev)
                peaks[name] = max(peaks.get(name, 0.0), cores)
            last[name] = (usec, now)


async def probe_health(url: str, stop: asyncio.Event, times: list[float]) -> None:
    """Time a health request every 2 s while the test runs."""
    async with httpx.AsyncClient(timeout=10) as client:
        while not stop.is_set():
            started = time.perf_counter()
            try:
                (await client.get(url)).raise_for_status()
                times.append(time.perf_counter() - started)
            except httpx.HTTPError:
                times.append(float("inf"))
            await asyncio.sleep(2.0)


def direct_sender(url: str) -> Callable[[bytes, str], Awaitable[dict]]:
    """Post straight to one engine URL."""

    async def send(audio: bytes, name: str) -> dict:
        async with httpx.AsyncClient(timeout=1800) as client:
            resp = await client.post(
                f"{url}/audio/transcriptions",
                data={"language": "auto"},
                files={"file": (name, audio)},
            )
            resp.raise_for_status()
            body = resp.json()
        return {"text": body.get("text", ""), "duration": body.get("duration")}

    return send


def app_sender(
    app_path: str, urls: list[str]
) -> Callable[[bytes, str], Awaitable[dict]]:
    """Post through ai-toolkit's instance selection over ``urls``."""
    sys.path.insert(0, app_path)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    os.environ["FREE_STT_BASE_URLS"] = ",".join(urls)
    from apps.transcribe import free_engine
    from server.config import Settings

    Settings.free_stt_base_urls = urls
    Settings.free_stt_base_url = urls[0]
    Settings.free_fallback_job_timeout_seconds = 1800

    async def send(audio: bytes, name: str) -> dict:
        result = await free_engine.get_engine().transcribe_result(audio, filename=name)
        return {"text": result.text, "duration": result.duration}

    return send


async def run(args: argparse.Namespace) -> dict:
    """Run one scenario and return its measurements."""
    long_audio = Path(args.long_file).read_bytes() if args.long else b""
    short_audio = Path(args.short_file).read_bytes() if args.short_file else b""
    send = (
        app_sender(args.app_path, args.url)
        if args.app_path
        else direct_sender(args.url[0])
    )
    paths = {name: container_cgroup(name) for name in args.container}
    stop, peaks, health = asyncio.Event(), {}, []
    watchers = [asyncio.create_task(sample_cpu(paths, stop, peaks))]
    if args.health_url:
        watchers.append(
            asyncio.create_task(probe_health(args.health_url, stop, health))
        )
    started = time.perf_counter()

    async def one(kind: str, index: int, audio: bytes, delay: float) -> dict:
        await asyncio.sleep(delay)
        sent = time.perf_counter()
        try:
            out = await send(audio, f"{kind}-{index}.ogg")
            error = None
        except Exception as exc:
            out, error = {"text": "", "duration": None}, f"{type(exc).__name__}: {exc}"
        return {
            "kind": kind, "index": index, "sent_s": round(sent - started, 2),
            "total_s": round(time.perf_counter() - sent, 2),
            "audio_s": out["duration"], "chars": len(out["text"]), "error": error,
            "text": out["text"] if args.keep_text else None,
        }  # fmt: skip

    async def stopper() -> None:
        await asyncio.sleep(args.stop)
        subprocess.run(
            ["docker", "stop", "-t", "1", args.stop_container],
            check=True,
            capture_output=True,
        )

    jobs = [one("long", i, long_audio, 0.0) for i in range(args.long)]
    if short_audio:
        jobs.append(one("short", 0, short_audio, args.delay if args.long else 0.0))
    stopping = asyncio.create_task(stopper()) if args.stop_container else None
    results = await asyncio.gather(*jobs)
    if stopping:
        await stopping
    stop.set()
    await asyncio.gather(*watchers, return_exceptions=True)
    finite = [t for t in health if t != float("inf")]
    return {
        "scenario": args.name,
        "wall_s": round(time.perf_counter() - started, 2),
        "jobs": results,
        "peak_cores": {k: round(v, 2) for k, v in peaks.items()},
        "peak_memory_gib": {
            name: round(memory_peak(path) / 2**30, 2) for name, path in paths.items()
        },
        "health": {
            "probes": len(health),
            "failed": len(health) - len(finite),
            "max_s": round(max(finite), 3) if finite else None,
            "median_s": round(sorted(finite)[len(finite) // 2], 3) if finite else None,
            "p95_s": round(sorted(finite)[int(len(finite) * 0.95)], 3)
            if finite
            else None,
            "over_1s": sum(t > 1.0 for t in finite),
        }
        if args.health_url
        else None,
    }


def main() -> None:
    """Parse arguments, run the scenario, print JSON (and append to --out)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="run")
    parser.add_argument("--url", action="append", required=True)
    parser.add_argument("--long-file")
    parser.add_argument("--short-file")
    parser.add_argument("--long", type=int, default=0)
    parser.add_argument("--delay", type=float, default=1.0)
    parser.add_argument("--container", action="append", default=[])
    parser.add_argument("--app-path")
    parser.add_argument("--health-url")
    parser.add_argument("--stop", type=float, default=0.0)
    parser.add_argument("--stop-container")
    parser.add_argument("--keep-text", action="store_true")
    parser.add_argument("--out")
    args = parser.parse_args()
    report = asyncio.run(run(args))
    line = json.dumps(report, ensure_ascii=False)
    sys.stdout.write(line + "\n")
    if args.out:
        with open(args.out, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


if __name__ == "__main__":
    main()
