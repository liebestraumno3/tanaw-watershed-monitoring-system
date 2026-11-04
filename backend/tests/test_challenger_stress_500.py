import asyncio
import io
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from app.main import app, global_exception_handler


# ---------------------------------------------------------------------------
# Test Helpers & Hostile Exceptions
# ---------------------------------------------------------------------------

class TrickyFormatException(Exception):
    pass


class BrokenStrException(Exception):
    def __str__(self):
        raise RuntimeError("Exception.__str__ failed maliciously")

    def __repr__(self):
        return "<BrokenStrException malicious repr>"


class EvilUnicodeException(Exception):
    pass


# ---------------------------------------------------------------------------
# 1. Tricky Characters & Format Specifiers in Exception Messages
# ---------------------------------------------------------------------------

TRICKY_PAYLOADS = [
    # Format specifiers
    "%s %d %x %f %o %e %g %c %p %n %%",
    "%(message)s %(asctime)s %(levelname)s %(name)s %(nonexistent)s",
    "%99999999999999999999999s",
    "%.0f %.*s %*d %z",
    "%",
    "%%%",
    "%s%s%s%s%s%s%s%s%s%s",
    # Curly braces & template injection attempts
    "{0} {self} {__class__} {__globals__}",
    "{{curly_braces}} {unclosed",
    "${ENV_VAR} #{ruby_style} %{other_style}",
    # Unicode, RTL, Emojis, Control characters
    "💥 💣 🚨 💀 🐛 👾 🚀 \U0001F600 \U0001F92F",
    "日本語 / 中文 / 한국어 / עִבְרִית / العربية / Русский",
    "H̷̛͉e̷̳̓ḻ̶́ĺ̶̝o̸̞͑ ̵̠̈W̴̞͒ö̷͚́ṙ̴͇ļ̶͝d̷̰͊",  # Zalgo
    "\x00\x01\x02\x07\x08\x0b\x0c\x1b[31;1mANSI_RED\x1b[0m",  # Control codes
    "\r\n\t\v\f",
    # Long strings
    "A" * 50_000,
    ("%s" * 5_000),
]


@pytest.mark.parametrize("payload", TRICKY_PAYLOADS, ids=[f"payload_{i}" for i in range(len(TRICKY_PAYLOADS))])
def test_global_500_handler_tricky_formatting_strings(payload):
    """Verify logger.error never crashes when exception message contains hostile format strings."""
    mock_request = Request({"type": "http", "method": "GET", "path": "/test-tricky", "headers": []})
    
    log_stream = io.StringIO()
    handler = logging.StreamHandler(log_stream)
    logger = logging.getLogger("app.main")
    logger.addHandler(handler)
    try:
        try:
            raise TrickyFormatException(payload)
        except TrickyFormatException as exc:
            response = asyncio.run(global_exception_handler(mock_request, exc))

        assert response.status_code == 500
        data = json.loads(response.body.decode("utf-8"))
        assert data == {"detail": "Internal server error"}
        
        # Verify log output was written
        output = log_stream.getvalue()
        assert "Unhandled exception:" in output
    finally:
        logger.removeHandler(handler)


def test_global_500_handler_broken_str_exception():
    """Verify handler survives even if exception.__str__() raises an error."""
    mock_request = Request({"type": "http", "method": "GET", "path": "/test-broken-str", "headers": []})
    
    try:
        raise BrokenStrException("initial payload")
    except BrokenStrException as exc:
        response = asyncio.run(global_exception_handler(mock_request, exc))

    assert response.status_code == 500
    data = json.loads(response.body.decode("utf-8"))
    assert data == {"detail": "Internal server error"}


def test_global_500_handler_exception_chain():
    """Verify deeply nested exception cause/context chains log cleanly and return 500."""
    mock_request = Request({"type": "http", "method": "GET", "path": "/test-chain", "headers": []})

    try:
        try:
            try:
                raise ValueError("Root cause level 1: %s %d")
            except ValueError as e1:
                raise KeyError("Intermediate error level 2: {key}") from e1
        except KeyError as e2:
            raise RuntimeError("Final error level 3: 💥") from e2
    except RuntimeError as exc:
        response = asyncio.run(global_exception_handler(mock_request, exc))

    assert response.status_code == 500
    data = json.loads(response.body.decode("utf-8"))
    assert data == {"detail": "Internal server error"}


# ---------------------------------------------------------------------------
# 2. Concurrency & Stress Testing
# ---------------------------------------------------------------------------

def test_global_500_handler_concurrency_threads():
    """Stress test global_exception_handler concurrently across 50 threads with varying exceptions."""
    mock_request = Request({"type": "http", "method": "GET", "path": "/test-concurrency", "headers": []})
    results = []
    errors = []

    def run_handler_worker(worker_id: int):
        try:
            msg = f"Worker {worker_id}: %s %d \U0001F600 payload-{worker_id}"
            try:
                raise RuntimeError(msg)
            except RuntimeError as exc:
                res = asyncio.run(global_exception_handler(mock_request, exc))
                results.append((res.status_code, json.loads(res.body.decode("utf-8"))))
        except Exception as e:
            errors.append(e)

    with ThreadPoolExecutor(max_workers=16) as executor:
        futures = [executor.submit(run_handler_worker, i) for i in range(50)]
        for f in futures:
            f.result()

    assert len(errors) == 0, f"Encountered errors during concurrent handler execution: {errors}"
    assert len(results) == 50
    for status_code, body in results:
        assert status_code == 500
        assert body == {"detail": "Internal server error"}


def test_global_500_handler_async_concurrency():
    """Stress test global_exception_handler with 100 concurrent async coroutines."""
    mock_request = Request({"type": "http", "method": "GET", "path": "/test-async-concurrency", "headers": []})

    async def run_all():
        async def coroutine_worker(i: int):
            try:
                raise ValueError(f"Async worker {i}: %x %s %n")
            except ValueError as exc:
                res = await global_exception_handler(mock_request, exc)
                assert res.status_code == 500
                assert json.loads(res.body.decode("utf-8")) == {"detail": "Internal server error"}

        tasks = [coroutine_worker(i) for i in range(100)]
        await asyncio.gather(*tasks)

    asyncio.run(run_all())


def test_testclient_concurrent_fault_injections():
    """End-to-end TestClient requests hitting fault-injected routes concurrently."""
    test_app = TestClient(app, raise_server_exceptions=False)

    @app.get("/_test_stress_fault_{route_id}")
    def dynamic_fault_route(route_id: int):
        if route_id % 3 == 0:
            raise KeyError(f"KeyError with tricky formatting: %s %d {route_id}")
        elif route_id % 3 == 1:
            raise TypeError(f"TypeError with unicode: 💥 💣 {route_id}")
        else:
            raise RuntimeError(f"RuntimeError normal {route_id}")

    def call_faulty_route(i: int):
        return test_app.get(f"/_test_stress_fault_{i}")

    with ThreadPoolExecutor(max_workers=8) as executor:
        responses = list(executor.map(call_faulty_route, range(30)))

    for res in responses:
        assert res.status_code == 500
        assert res.json() == {"detail": "Internal server error"}
        assert "traceback" not in res.json()
