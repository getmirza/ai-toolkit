"""Credentials never reach log lines or Sentry payloads (utils.secret_scrub)."""

from __future__ import annotations

import io
import logging
import sys

import httpx
import pytest

from utils import secret_scrub
from utils.secret_scrub import (
    REDACTED,
    ScrubbingFormatter,
    SecretScrubFilter,
    install_log_scrubbing,
    scrub_data,
    scrub_text,
)

pytestmark = pytest.mark.unit

# Real-looking but fabricated credentials (same shapes as production events).
SIGV2_URL = (
    "https://rfs.uln.me/test/media/0197f464-46e0-7392-a54f-b08f07be6926/"
    "d8611e7869cf3e063a1f324e1027179455556a36349ebaa6d40cf5349ec0d060"
    "?AWSAccessKeyId=EXAMPLEKEYID1234ABCD"
    "&Signature=b4pokGuYYj%2BFOmZdREJvBgknRDo%3D&Expires=1792591207"
)
SIGV4_URL = (
    "https://s3.eu-central-1.amazonaws.com/media/report.docx"
    "?X-Amz-Algorithm=AWS4-HMAC-SHA256"
    "&X-Amz-Credential=AKIAIOSFODNN7EXAMPLE%2F20261020%2Fus-east-1%2Fs3%2Faws4_request"
    "&X-Amz-Date=20261020T122623Z&X-Amz-Expires=3600&X-Amz-SignedHeaders=host"
    "&X-Amz-Security-Token=FwoGZXIvYXdzEXAMPLEsessionTOKEN"
    "&X-Amz-Signature=9f2c1d0e8b7a6f5e4d3c2b1a0f9e8d7c6b5a4f3e2d1c0b9a8f7e6d5c4b3a2f1e"
)
BOT_URL = "https://tapi.bale.ai/bot1234567890:AAH3xY_example-TokenValue987/getUpdates"
JWT = (
    "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9"
    ".eyJzdWIiOiIwMTk3ZjQ2NCIsImV4cCI6MTc5MjU5MTIwN30"
    ".c2lnbmF0dXJlLWV4YW1wbGUtdmFsdWUtMTIzNDU2"
)
SECRETS = (
    "EXAMPLEKEYID1234ABCD",
    "b4pokGuYYj",
    "AKIAIOSFODNN7EXAMPLE",
    "FwoGZXIvYXdzEXAMPLEsessionTOKEN",
    "9f2c1d0e8b7a6f5e",
    "AAH3xY_example-TokenValue987",
    "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9",
)


def _leaks(text: str) -> list[str]:
    return [secret for secret in SECRETS if secret in text]


class TestScrubText:
    def test_sigv2_presigned_url_keeps_host_path_and_expiry(self) -> None:
        out = scrub_text(SIGV2_URL)
        assert _leaks(out) == []
        assert out.startswith("https://rfs.uln.me/test/media/0197f464-46e0-7392")
        assert f"AWSAccessKeyId={REDACTED}" in out
        assert f"Signature={REDACTED}" in out
        assert "Expires=1792591207" in out

    def test_sigv4_presigned_url(self) -> None:
        out = scrub_text(SIGV4_URL)
        assert _leaks(out) == []
        assert out.startswith(
            "https://s3.eu-central-1.amazonaws.com/media/report.docx?"
        )
        for name in ("Credential", "Security-Token", "Signature"):
            assert f"X-Amz-{name}={REDACTED}" in out
        # Not secrets, and needed to tell an expired URL from a bad one.
        for kept in (
            "X-Amz-Algorithm=AWS4-HMAC-SHA256",
            "X-Amz-Date=20261020T122623Z",
            "X-Amz-Expires=3600",
            "X-Amz-SignedHeaders=host",
        ):
            assert kept in out

    def test_httpx_info_line(self) -> None:
        line = f'HTTP Request: GET {SIGV2_URL} "HTTP/1.1 404 Not Found"'
        out = scrub_text(line)
        assert _leaks(out) == []
        assert out.endswith('"HTTP/1.1 404 Not Found"')

    def test_httpx_status_error_message(self) -> None:
        message = (
            f"Client error '404 Not Found' for url '{SIGV2_URL}'\n"
            "For more information check: "
            "https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/404"
        )
        out = scrub_text(message)
        assert _leaks(out) == []
        assert "Expires=1792591207'" in out
        assert out.endswith("/HTTP/Status/404")

    def test_bare_query_string(self) -> None:
        query = "AWSAccessKeyId=EXAMPLEKEYID1234ABCD&Signature=b4pokGuYYj%3D&Expires=1"
        assert scrub_text(query) == (
            f"AWSAccessKeyId={REDACTED}&Signature={REDACTED}&Expires=1"
        )

    def test_webhook_token_in_access_log(self) -> None:
        line = '10.0.0.5:4410 - "POST /api/ai/v1/transcribes/x/webhook?token=s3cr3tW3bh00k HTTP/1.1" 200'
        assert "s3cr3tW3bh00k" not in scrub_text(line)

    @pytest.mark.parametrize(
        "url",
        [
            BOT_URL,
            "https://tapi.bale.ai/file/bot1234567890:AAH3xY_example-TokenValue987/photos/a.jpg",
            "https://api.telegram.org/bot1234567890:AAH3xY_example-TokenValue987/sendMessage",
        ],
    )
    def test_bot_token_urls(self, url: str) -> None:
        out = scrub_text(url)
        assert _leaks(out) == []
        assert f"/bot{REDACTED}/" in out

    @pytest.mark.parametrize(
        "text",
        [
            f"Authorization: Bearer {JWT}",
            "{'authorization': 'Bearer AAH3xY_example-TokenValue987'}",
            "headers={'X-Api-Key': 'EXAMPLEKEYID1234ABCD', 'accept': '*/*'}",
            "Proxy-Authorization: Basic AAH3xY_example-TokenValue987",
            "x-mirza-events-key=EXAMPLEKEYID1234ABCD",
        ],
    )
    def test_authorization_values(self, text: str) -> None:
        out = scrub_text(text)
        assert _leaks(out) == []
        assert REDACTED in out

    def test_bearer_and_jwt_anywhere(self) -> None:
        assert _leaks(scrub_text(f"retrying with Bearer {JWT}")) == []
        assert _leaks(scrub_text(f"token was {JWT} (expired)")) == []

    @pytest.mark.parametrize(
        "text",
        [
            "task terminal task_type=promptic outcome=completed attempt=1",
            "max_tokens=512 prompt_tokens=10 usage_id=01a1594d-4af9",
            "GET http://media:8000/api/media/v1/f/01a1594d?signed_url=true 307",
            "https://example.com/search?keyword=x&monkey=1",
            "basic information about the authorization flow",
            "Token expired for user 0197f464",
        ],
    )
    def test_text_without_credentials_is_unchanged(self, text: str) -> None:
        assert scrub_text(text) == text

    def test_idempotent(self) -> None:
        for text in (SIGV2_URL, SIGV4_URL, BOT_URL, f"Authorization: Bearer {JWT}"):
            once = scrub_text(text)
            assert scrub_text(once) == once


class TestScrubData:
    def test_nested_event_like_structure(self) -> None:
        data = {
            "message": f"failed {BOT_URL}",
            "request": {
                "url": "http://ai-toolkit:8000/api/ai/v1/convert",
                "query_string": "token=s3cr3tW3bh00k",
                "headers": {
                    "Authorization": "Bearer AAH3xY_example-TokenValue987",
                    "X-Api-Key": "EXAMPLEKEYID1234ABCD",
                    "content-type": "application/json",
                },
            },
            "breadcrumbs": {
                "values": [
                    {
                        "category": "httplib",
                        "data": {
                            "url": SIGV2_URL.split("?")[0],
                            "http.query": SIGV2_URL.split("?")[1],
                        },
                    },
                    ("tuple", SIGV4_URL),
                    42,
                ]
            },
        }
        assert scrub_data(data) is data
        text = repr(data)
        assert _leaks(text) == []
        assert "s3cr3tW3bh00k" not in text
        assert data["request"]["headers"]["content-type"] == "application/json"
        assert data["request"]["headers"]["X-Api-Key"] == REDACTED
        assert data["breadcrumbs"]["values"][2] == 42

    def test_depth_guard_returns_value_unchanged(self) -> None:
        deep = {"url": SIGV2_URL}
        assert scrub_data(deep, depth=33) is deep
        assert deep["url"] == SIGV2_URL


def _record(
    msg: object, args: object = (), name: str = "httpx", exc_info: object = None
) -> logging.LogRecord:
    return logging.LogRecord(
        name,
        logging.INFO,
        __file__,
        1,
        msg,
        args,
        exc_info,  # type: ignore[arg-type]
    )


class TestSecretScrubFilter:
    def test_httpx_record_keeps_template_and_argument_shape(self) -> None:
        record = _record(
            'HTTP Request: %s %s "%s %d %s"',
            ("GET", httpx.URL(SIGV2_URL), "HTTP/1.1", 404, "Not Found"),
        )
        assert SecretScrubFilter().filter(record) is True
        assert record.msg == 'HTTP Request: %s %s "%s %d %s"'
        assert isinstance(record.args, tuple)
        assert len(record.args) == 5
        assert record.args[3] == 404
        assert _leaks(record.getMessage()) == []

    def test_mapping_args(self) -> None:
        record = _record("fetch %(url)s", ({"url": SIGV4_URL},))
        SecretScrubFilter().filter(record)
        assert _leaks(record.getMessage()) == []

    def test_clean_record_is_untouched(self) -> None:
        args = ("t1", 3)
        record = _record("task=%s attempt=%d", args)
        SecretScrubFilter().filter(record)
        assert record.args is args

    def test_secret_only_in_repr_collapses_to_scrubbed_text(self) -> None:
        class Opaque:
            def __str__(self) -> str:
                return "opaque"

            def __repr__(self) -> str:
                return f"Opaque({SIGV2_URL!r})"

        record = _record("value=%r", (Opaque(),))
        SecretScrubFilter().filter(record)
        assert record.args == ()
        assert _leaks(record.getMessage()) == []

    def test_unformattable_record_is_left_to_logging(self) -> None:
        record = _record("%d items", ("not-a-number",))
        assert SecretScrubFilter().filter(record) is True
        assert record.args == ("not-a-number",)


class TestFormatterAndInstall:
    def test_formatter_scrubs_exception_text(self) -> None:
        request = httpx.Request("GET", SIGV2_URL)
        response = httpx.Response(404, request=request)
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError:
            record = _record(
                "Converter DOCX dual-write failed", exc_info=sys.exc_info()
            )
        out = ScrubbingFormatter(None).format(record)
        assert "HTTPStatusError" in out
        assert _leaks(out) == []

    def test_install_is_idempotent_and_scrubs_propagated_records(self) -> None:
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        handler.setFormatter(logging.Formatter("%(name)s %(message)s"))
        root = logging.getLogger()
        httpx_logger = logging.getLogger("httpx")
        app_logger = logging.getLogger("apps.media.test_scrub")
        saved = {
            name: list(logging.getLogger(name).filters)
            for name in secret_scrub.SCRUBBED_LOGGERS
        }
        saved_disabled = (httpx_logger.disabled, app_logger.disabled)
        saved_handlers, saved_level = root.handlers[:], root.level
        httpx_logger.disabled = app_logger.disabled = False
        root.handlers = [handler]  # keep pytest's own handlers out of this test
        root.setLevel(logging.INFO)
        try:
            install_log_scrubbing()
            install_log_scrubbing()
            assert httpx_logger.filters.count(secret_scrub._FILTER) == 1
            assert handler.filters.count(secret_scrub._FILTER) == 1
            assert isinstance(handler.formatter, ScrubbingFormatter)
            assert not isinstance(handler.formatter.inner, ScrubbingFormatter)

            httpx_logger.warning("HTTP Request: GET %s", httpx.URL(BOT_URL))
            app_logger.warning("upload url=%s", SIGV4_URL)
            output = stream.getvalue()
            assert "httpx HTTP Request: GET https://tapi.bale.ai/bot" in output
            assert "apps.media.test_scrub upload url=https://s3." in output
            assert _leaks(output) == []
        finally:
            root.handlers = saved_handlers
            root.setLevel(saved_level)
            for name, filters in saved.items():
                logging.getLogger(name).filters[:] = filters
            httpx_logger.disabled, app_logger.disabled = saved_disabled

    def test_uvicorn_access_formatter_still_unpacks_args(self) -> None:
        from uvicorn.logging import AccessFormatter

        record = logging.LogRecord(
            "uvicorn.access",
            logging.INFO,
            __file__,
            1,
            '%s - "%s %s HTTP/%s" %d',
            (
                "10.0.0.5:4410",
                "POST",
                "/api/ai/v1/transcribes/x/webhook?token=s3cr3tW3bh00k",
                "1.1",
                200,
            ),
            None,
        )
        SecretScrubFilter().filter(record)
        line = ScrubbingFormatter(AccessFormatter(use_colors=False)).format(record)
        assert "s3cr3tW3bh00k" not in line
        assert "/webhook?token=" in line
        assert line.rstrip().endswith("200")
