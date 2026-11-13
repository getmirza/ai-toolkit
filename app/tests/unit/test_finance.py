"""Unit tests for finance utilities."""

import logging
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from ufaas import exceptions


@pytest.mark.unit
class TestGetQuota:
    """Tests for get_quota function."""

    async def test_returns_infinity_when_no_api_key(self) -> None:
        """get_quota should return infinity when finance API key is not set."""
        from utils.billing.finance import get_quota

        with patch("utils.billing.finance.Settings") as mock_settings:
            mock_settings.finance_api_key = None

            result = await get_quota("user_123")

        assert result == Decimal("inf")

    async def test_returns_quota_from_api(self) -> None:
        """get_quota should return quota from the finance API."""
        from utils.billing.finance import get_quota

        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = {"quota": "500.00"}

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with (
            patch("utils.billing.finance.Settings") as mock_settings,
            patch("utils.billing.finance.get_ufaas_client") as mock_get_client,
        ):
            mock_settings.finance_api_key = "test_key"
            mock_get_client.return_value.__aenter__ = AsyncMock(
                return_value=mock_client
            )
            mock_get_client.return_value.__aexit__ = AsyncMock(return_value=False)

            # Mock QuotaSchema
            with patch("utils.billing.finance.QuotaSchema") as mock_schema:
                mock_schema.model_validate.return_value = MagicMock(
                    spendable=MagicMock(return_value=Decimal("500.00"))
                )
                result = await get_quota("user_123")

        assert result == Decimal("500.00")

    async def test_forwards_workspace_id_when_provided(self) -> None:
        """get_quota should pass workspace_id through as a query param."""
        from utils.billing.finance import get_quota

        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = {"quota": "500.00"}

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)

        with (
            patch("utils.billing.finance.Settings") as mock_settings,
            patch("utils.billing.finance.get_ufaas_client") as mock_get_client,
            patch("utils.billing.finance.QuotaSchema") as mock_schema,
        ):
            mock_settings.finance_api_key = "test_key"
            mock_get_client.return_value.__aenter__ = AsyncMock(
                return_value=mock_client
            )
            mock_get_client.return_value.__aexit__ = AsyncMock(return_value=False)
            mock_schema.model_validate.return_value = MagicMock(
                spendable=MagicMock(return_value=Decimal("500.00"))
            )

            await get_quota("user_123", workspace_id="workspace_1")

        assert mock_client.get.call_args.kwargs["params"]["workspace_id"] == (
            "workspace_1"
        )

    async def test_omits_workspace_id_when_not_provided(self) -> None:
        """get_quota should not send workspace_id when it's absent."""
        from utils.billing.finance import get_quota

        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = {"quota": "500.00"}

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)

        with (
            patch("utils.billing.finance.Settings") as mock_settings,
            patch("utils.billing.finance.get_ufaas_client") as mock_get_client,
            patch("utils.billing.finance.QuotaSchema") as mock_schema,
        ):
            mock_settings.finance_api_key = "test_key"
            mock_get_client.return_value.__aenter__ = AsyncMock(
                return_value=mock_client
            )
            mock_get_client.return_value.__aexit__ = AsyncMock(return_value=False)
            mock_schema.model_validate.return_value = MagicMock(
                spendable=MagicMock(return_value=Decimal("500.00"))
            )

            await get_quota("user_123")

        assert "workspace_id" not in mock_client.get.call_args.kwargs["params"]


@pytest.mark.unit
class TestCheckQuota:
    """Tests for check_quota function."""

    async def test_returns_quota_when_sufficient(self) -> None:
        """check_quota should return quota when it's sufficient."""
        from utils.billing.finance import check_quota

        with patch(
            "utils.billing.finance.get_quota",
            new_callable=AsyncMock,
            return_value=Decimal("100"),
        ):
            result = await check_quota("user_123", 10.0)

        assert result == Decimal("100")

    async def test_raises_when_insufficient_and_raise_exception_true(self) -> None:
        """Raise InsufficientFundsError for insufficient quota."""
        from ufaas import exceptions

        from utils.billing.finance import check_quota

        with (
            patch(
                "utils.billing.finance.get_quota",
                new_callable=AsyncMock,
                return_value=Decimal("5"),
            ),
            pytest.raises(exceptions.InsufficientFundsError),
        ):
            await check_quota("user_123", 10.0, raise_exception=True)

    async def test_returns_quota_when_insufficient_and_raise_exception_false(
        self,
    ) -> None:
        """Return quota without raising when raise_exception is false."""
        from utils.billing.finance import check_quota

        with patch(
            "utils.billing.finance.get_quota",
            new_callable=AsyncMock,
            return_value=Decimal("5"),
        ):
            result = await check_quota("user_123", 10.0, raise_exception=False)

        assert result == Decimal("5")

    async def test_forwards_workspace_id_to_get_quota(self) -> None:
        """check_quota should forward workspace_id to get_quota."""
        from utils.billing.finance import check_quota

        with patch(
            "utils.billing.finance.get_quota",
            new_callable=AsyncMock,
            return_value=Decimal("100"),
        ) as mock_get_quota:
            await check_quota("user_123", 10.0, workspace_id="workspace_1")

        mock_get_quota.assert_awaited_once_with("user_123", workspace_id="workspace_1")


@pytest.mark.unit
class TestCheckQuotaOrError:
    """Tests for check_quota_or_error function."""

    async def test_forwards_workspace_id_to_check_quota(self) -> None:
        """check_quota_or_error should forward workspace_id to check_quota."""
        from utils.billing.finance import check_quota_or_error

        with patch(
            "utils.billing.finance.check_quota",
            new_callable=AsyncMock,
            return_value=Decimal("100"),
        ) as mock_check_quota:
            result = await check_quota_or_error(
                "user_123", 10.0, workspace_id="workspace_1"
            )

        assert result == Decimal("100")
        mock_check_quota.assert_awaited_once_with(
            "user_123", 10.0, raise_exception=True, workspace_id="workspace_1"
        )

    async def test_raises_clean_402_on_insufficient_funds(self) -> None:
        """check_quota_or_error should convert InsufficientFundsError to a 402."""
        from fastapi_mongo_base.core.exceptions import BaseHTTPException

        from utils.billing.finance import (
            _insufficient_funds_error,
            check_quota_or_error,
        )

        with (
            patch(
                "utils.billing.finance.check_quota",
                new_callable=AsyncMock,
                side_effect=_insufficient_funds_error("not enough"),
            ),
            pytest.raises(BaseHTTPException) as exc_info,
        ):
            await check_quota_or_error("user_123", 10.0)

        assert exc_info.value.status_code == 402


@pytest.mark.unit
class TestMeterCost:
    """Tests for meter_cost function."""

    async def test_returns_none_when_no_api_key(self) -> None:
        """meter_cost should return None when finance API key is not set."""
        from utils.billing.finance import meter_cost

        with patch("utils.billing.finance.Settings") as mock_settings:
            mock_settings.finance_api_key = None

            result = await meter_cost("user_123", 5.0)

        assert result is None

    async def test_records_usage_when_api_key_set(self) -> None:
        """meter_cost should record usage when API key is configured."""
        from utils.billing.finance import meter_cost

        mock_usage = MagicMock()
        mock_usage.uid = "usage_123"
        mock_usage.amount = Decimal("5.0")

        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = {"uid": "usage_123", "amount": "5.0"}

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)

        with (
            patch("utils.billing.finance.Settings") as mock_settings,
            patch("utils.billing.finance.get_ufaas_client") as mock_get_client,
            patch("utils.billing.finance.UsageSchema") as mock_schema,
        ):
            mock_settings.finance_api_key = "test_key"
            mock_get_client.return_value.__aenter__ = AsyncMock(
                return_value=mock_client
            )
            mock_get_client.return_value.__aexit__ = AsyncMock(return_value=False)
            mock_schema.model_validate.return_value = mock_usage

            result = await meter_cost("user_123", 5.0)

        assert result == mock_usage

    async def test_logs_manual_verify_marker_on_success(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Successful metering must emit the task.1_4.manual_verify marker."""
        from utils.billing.finance import meter_cost

        mock_usage = MagicMock()
        mock_usage.uid = "usage_mv"
        mock_usage.amount = Decimal("1.2")

        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = {"uid": "usage_mv", "amount": "1.2"}

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)

        with (
            patch("utils.billing.finance.Settings") as mock_settings,
            patch("utils.billing.finance.get_ufaas_client") as mock_get_client,
            patch("utils.billing.finance.UsageSchema") as mock_schema,
            caplog.at_level(logging.INFO, logger="utils.billing.finance"),
        ):
            mock_settings.finance_api_key = "test_key"
            mock_get_client.return_value.__aenter__ = AsyncMock(
                return_value=mock_client
            )
            mock_get_client.return_value.__aexit__ = AsyncMock(return_value=False)
            mock_schema.model_validate.return_value = mock_usage

            await meter_cost(
                "user_123",
                1.2,
                meta_data={"service": "youtube", "task_uid": "task-yt"},
                workspace_id="ws-1",
            )

        assert any(
            "task.1_4.manual_verify metered service=youtube amount=1.2" in message
            and "user_id=user_123" in message
            and "workspace_id=ws-1" in message
            and "usage_id=usage_mv" in message
            and "idempotency_key=ai-toolkit:youtube:task-yt" in message
            for message in caplog.messages
        )

    async def test_forwards_workspace_id_in_usage_schema(self) -> None:
        """meter_cost should stamp workspace_id onto the created usage record."""
        from utils.billing.finance import meter_cost

        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = {"uid": "usage_123", "amount": "5.0"}

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)

        with (
            patch("utils.billing.finance.Settings") as mock_settings,
            patch("utils.billing.finance.get_ufaas_client") as mock_get_client,
            patch("utils.billing.finance.UsageSchema") as mock_schema,
        ):
            mock_settings.finance_api_key = "test_key"
            mock_get_client.return_value.__aenter__ = AsyncMock(
                return_value=mock_client
            )
            mock_get_client.return_value.__aexit__ = AsyncMock(return_value=False)
            mock_schema.model_validate.return_value = MagicMock()

            await meter_cost("user_123", 5.0, workspace_id="workspace_1")

        sent_body = mock_client.post.call_args.kwargs["json"]
        assert sent_body["workspace_id"] == "workspace_1"

    async def test_derives_idempotency_key_from_task_metadata(self) -> None:
        from utils.billing.finance import meter_cost

        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = {"uid": "usage_123", "amount": "5.0"}
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)

        with (
            patch("utils.billing.finance.Settings") as mock_settings,
            patch("utils.billing.finance.get_ufaas_client") as mock_get_client,
            patch("utils.billing.finance.UsageSchema") as mock_schema,
        ):
            mock_settings.finance_api_key = "test_key"
            mock_get_client.return_value.__aenter__ = AsyncMock(
                return_value=mock_client
            )
            mock_get_client.return_value.__aexit__ = AsyncMock(return_value=False)
            mock_schema.model_validate.return_value = MagicMock()

            await meter_cost(
                "user_123",
                5.0,
                meta_data={"service": "ocr", "task_uid": "task-1"},
            )

        sent_body = mock_client.post.call_args.kwargs["json"]
        assert sent_body["idempotency_key"] == "ai-toolkit:ocr:task-1"

    async def test_retries_task_usage_safely_with_idempotency_key(self) -> None:
        from utils.billing.finance import meter_cost

        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = {"uid": "usage_123", "amount": "5.0"}
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(
            side_effect=[httpx.ReadTimeout("lost response"), mock_response]
        )

        with (
            patch("utils.billing.finance.Settings") as mock_settings,
            patch("utils.billing.finance.get_ufaas_client") as mock_get_client,
            patch("utils.billing.finance.UsageSchema") as mock_schema,
            patch("utils.billing.finance.asyncio.sleep", AsyncMock()),
        ):
            mock_settings.finance_api_key = "test_key"
            mock_get_client.return_value.__aenter__ = AsyncMock(
                return_value=mock_client
            )
            mock_get_client.return_value.__aexit__ = AsyncMock(return_value=False)
            mock_schema.model_validate.return_value = MagicMock(uid="usage_123")

            await meter_cost(
                "user_123",
                5.0,
                meta_data={"service": "ocr", "task_uid": "task-1"},
            )

        assert mock_client.post.await_count == 2


@pytest.mark.unit
class TestInsufficientFundsError:
    """Tests for _insufficient_funds_error function."""

    def test_constructs_error_normally(self) -> None:
        """Should construct InsufficientFundsError with message."""
        from utils.billing.finance import _insufficient_funds_error

        error = _insufficient_funds_error("test error")
        assert isinstance(error, exceptions.InsufficientFundsError)

    def test_fallback_construct_on_type_error(self) -> None:
        """Should fallback when constructor raises TypeError."""
        from utils.billing.finance import _insufficient_funds_error

        def raise_type_error(self: object, msg: str) -> None:
            raise TypeError

        with patch.object(
            exceptions.InsufficientFundsError, "__init__", raise_type_error
        ):
            error = _insufficient_funds_error("test error")
            assert error.status_code == 402
            assert error.__dict__["error_code"] == "insufficient_funds"
            assert error.detail == "test error"


@pytest.mark.unit
class TestLogMeteringFailure:
    """User 402 must not be logged as exception (Sentry AITOOLKIT-4)."""

    def test_http_402_is_warning_not_exception(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        import logging

        import httpx

        from utils.billing.finance import log_metering_failure

        request = httpx.Request("POST", "https://saas.example/usages")
        response = httpx.Response(402, request=request)
        exc = httpx.HTTPStatusError(
            "Payment Required", request=request, response=response
        )
        with caplog.at_level(logging.WARNING):
            log_metering_failure("task-1", exc, kind="webhook")
        assert any("Insufficient quota" in rec.message for rec in caplog.records)
        assert not any(rec.levelno >= logging.ERROR for rec in caplog.records)

    def test_other_errors_still_use_exception(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        import logging

        from utils.billing.finance import log_metering_failure

        with caplog.at_level(logging.ERROR):
            log_metering_failure("task-1", RuntimeError("boom"), kind="webhook")
        assert any(rec.levelno >= logging.ERROR for rec in caplog.records)


@pytest.mark.unit
class TestPricingConfig:
    """Tests for pricing_config function."""

    def test_returns_defaults_when_no_pricing_configured(self) -> None:
        """Should return DEFAULT_PRICING when Settings has no pricing."""
        from utils.billing.finance import pricing_config

        with patch("utils.billing.finance.Settings") as mock_settings:
            mock_settings.pricing = None
            result = pricing_config()

        assert "text" in result
        assert "ocr" in result
        assert "transcribe" in result
        assert "youtube" in result

    def test_merges_with_configured_pricing(self) -> None:
        """Should merge DEFAULT_PRICING with configured pricing."""
        from utils.billing.finance import pricing_config

        custom = {"text": {"markup": 2.0}}
        with patch("utils.billing.finance.Settings") as mock_settings:
            mock_settings.pricing = custom
            result = pricing_config()

        assert result["text"]["markup"] == pytest.approx(2.0)


@pytest.mark.unit
class TestEstimateTextCost:
    """Tests for estimate_text_cost function."""

    def test_uses_raw_cost(self) -> None:
        """Should use raw_cost when provided."""
        from utils.billing.finance import estimate_text_cost

        with patch(
            "utils.billing.finance.pricing_config",
            return_value={"text": {"markup": 1.0}},
        ):
            result = estimate_text_cost(raw_cost=10.0)

        assert result == pytest.approx(10.0)

    def test_uses_total_tokens_from_usage(self) -> None:
        """Should use total_tokens from usage dict."""
        from utils.billing.finance import estimate_text_cost

        with patch(
            "utils.billing.finance.pricing_config",
            return_value={
                "text": {"markup": 1.0, "default_per_1k_tokens": 2.0, "models": {}}
            },
        ):
            result = estimate_text_cost(usage={"total_tokens": 1000})

        assert result == pytest.approx(2.0)

    def test_falls_back_to_prompt_completion_tokens(self) -> None:
        """Should sum prompt and completion tokens when total_tokens missing."""
        from utils.billing.finance import estimate_text_cost

        with patch(
            "utils.billing.finance.pricing_config",
            return_value={
                "text": {"markup": 1.0, "default_per_1k_tokens": 2.0, "models": {}}
            },
        ):
            result = estimate_text_cost(
                usage={"prompt_tokens": 400, "completion_tokens": 600}
            )

        assert result == pytest.approx(2.0)

    def test_uses_model_specific_pricing(self) -> None:
        """Should use model-specific per_1k_tokens."""
        from utils.billing.finance import estimate_text_cost

        with patch(
            "utils.billing.finance.pricing_config",
            return_value={
                "text": {
                    "markup": 1.0,
                    "default_per_1k_tokens": 1.0,
                    "models": {"gpt-4": {"per_1k_tokens": 3.0}},
                }
            },
        ):
            result = estimate_text_cost(usage={"total_tokens": 1000}, model="gpt-4")

        assert result == pytest.approx(3.0)


@pytest.mark.unit
class TestEstimateOcrCost:
    """Tests for estimate_ocr_cost function."""

    def test_default_per_page(self) -> None:
        """Should use default per_page when no engine specified."""
        from utils.billing.finance import estimate_ocr_cost

        with patch(
            "utils.billing.finance.pricing_config",
            return_value={"ocr": {"default_per_page": 5.0, "engines": {}}},
        ):
            result = estimate_ocr_cost(pages=3)

        assert result == pytest.approx(15.0)

    def test_engine_specific_pricing(self) -> None:
        """Should use engine-specific per_page."""
        from utils.billing.finance import estimate_ocr_cost

        with patch(
            "utils.billing.finance.pricing_config",
            return_value={
                "ocr": {
                    "default_per_page": 1.0,
                    "engines": {"paddle": {"per_page": 2.0}},
                }
            },
        ):
            result = estimate_ocr_cost(pages=3, engine="paddle")

        assert result == pytest.approx(6.0)

    def test_applies_ocr_markup(self) -> None:
        from utils.billing.finance import estimate_ocr_cost

        with patch(
            "utils.billing.finance.pricing_config",
            return_value={
                "ocr": {"markup": 1.2, "default_per_page": 5.0, "engines": {}}
            },
        ):
            result = estimate_ocr_cost(pages=2)

        assert result == pytest.approx(12.0)

    def test_markup_1_0_charges_exactly_page_count(self) -> None:
        """With markup 1.0 the charged amount must equal page_count exactly."""
        from utils.billing.finance import estimate_ocr_cost

        with patch(
            "utils.billing.finance.pricing_config",
            return_value={
                "ocr": {"markup": 1.0, "default_per_page": 1.0, "engines": {}}
            },
        ):
            assert estimate_ocr_cost(pages=1, engine="document_intelligence") == (
                pytest.approx(1.0)
            )
            assert estimate_ocr_cost(pages=72, engine="llm") == pytest.approx(72.0)


@pytest.mark.unit
class TestEstimateTranscribeCost:
    """Tests for estimate_transcribe_cost function."""

    def test_default_provider_pricing(self) -> None:
        """Should use default provider pricing."""
        from utils.billing.finance import estimate_transcribe_cost

        with patch(
            "utils.billing.finance.pricing_config",
            return_value={"transcribe": {"providers": {"soniox": {"per_minute": 1.0}}}},
        ):
            result = estimate_transcribe_cost(minutes=5.0)

        assert result == pytest.approx(5.0)

    def test_custom_provider_pricing(self) -> None:
        """Should use specified provider pricing."""
        from utils.billing.finance import estimate_transcribe_cost

        with patch(
            "utils.billing.finance.pricing_config",
            return_value={"transcribe": {"providers": {"custom": {"per_minute": 2.0}}}},
        ):
            result = estimate_transcribe_cost(minutes=3.0, provider="custom")

        assert result == pytest.approx(6.0)

    def test_applies_transcribe_markup(self) -> None:
        from utils.billing.finance import estimate_transcribe_cost

        with patch(
            "utils.billing.finance.pricing_config",
            return_value={
                "transcribe": {
                    "markup": 1.2,
                    "providers": {"soniox": {"per_minute": 2.0}},
                }
            },
        ):
            result = estimate_transcribe_cost(minutes=3.0)

        assert result == pytest.approx(7.2)


@pytest.mark.unit
class TestOtherCostEstimators:
    def test_fixed_cost_applies_markup(self) -> None:
        from utils.billing.finance import estimate_fixed_cost

        with patch(
            "utils.billing.finance.pricing_config",
            return_value={"webpage": {"per_request": 2.0, "markup": 1.2}},
        ):
            assert estimate_fixed_cost("webpage", "per_request") == pytest.approx(2.4)

    def test_speech_cost_applies_markup(self) -> None:
        from utils.billing.finance import estimate_speech_cost

        with patch(
            "utils.billing.finance.pricing_config",
            return_value={"speech": {"default_per_1k_chars": 2.0, "markup": 1.2}},
        ):
            assert estimate_speech_cost(chars=1000) == pytest.approx(2.4)

    def test_image_cost_applies_model_price_and_markup(self) -> None:
        from utils.billing.finance import estimate_image_cost

        with patch(
            "utils.billing.finance.pricing_config",
            return_value={
                "image": {
                    "default_per_image": 1.0,
                    "markup": 1.2,
                    "models": {"model-a": {"per_image": 3.0}},
                }
            },
        ):
            assert estimate_image_cost(count=2, model="model-a") == pytest.approx(7.2)


@pytest.mark.unit
class TestEstimateYoutubeCost:
    """Tests for estimate_youtube_cost function."""

    def test_returns_per_request_cost(self) -> None:
        """Should return per_request from youtube pricing."""
        from utils.billing.finance import estimate_youtube_cost

        with patch(
            "utils.billing.finance.pricing_config",
            return_value={"youtube": {"per_request": 2.5}},
        ):
            result = estimate_youtube_cost()

        assert result == pytest.approx(2.5)


@pytest.mark.unit
class TestCancelUsage:
    """Tests for cancel_usage function."""

    async def test_returns_none_when_usage_id_is_empty(self) -> None:
        """Should return None when usage_id is empty."""
        from utils.billing.finance import cancel_usage

        result = await cancel_usage("")
        assert result is None

    async def test_without_api_key_the_refund_is_not_done(self) -> None:
        """No key means no HTTP request, so the coins are NOT back: not success."""
        from utils.billing.finance import RefundNotDoneError, cancel_usage

        with patch("utils.billing.finance.Settings") as mock_settings:
            mock_settings.finance_api_key = None
            with pytest.raises(RefundNotDoneError) as info:
                await cancel_usage("usage_123")

        assert info.value.retryable is True
        assert info.value.error_code == "finance_key_missing"

    async def test_returns_none_when_usage_id_is_none(self) -> None:
        from utils.billing.finance import cancel_usage

        result = await cancel_usage(None)
        assert result is None

    async def test_posts_cancel_when_configured(self) -> None:
        from utils.billing.finance import cancel_usage

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(
            return_value=httpx.Response(
                200,
                json={
                    "refund_contract": 1,
                    "outcome": "restored",
                    "usable": True,
                    "returned_coins": "1",
                    "manual_credit_coins": "0",
                    "unusable_coins": "0",
                    "amount": "1",
                    "replay_of": None,
                },
            )
        )

        with (
            patch("utils.billing.finance.Settings") as mock_settings,
            patch("utils.billing.finance.get_ufaas_client") as mock_get_client,
        ):
            mock_settings.finance_api_key = "test_key"
            mock_get_client.return_value.__aenter__ = AsyncMock(
                return_value=mock_client
            )
            mock_get_client.return_value.__aexit__ = AsyncMock(return_value=False)
            await cancel_usage("usage_123")

        mock_client.post.assert_awaited_once_with("/usages/usage_123/cancel")


@pytest.mark.unit
class TestAsFloatAndPricingSection:
    def test_as_float_coerces_and_rejects_bool(self) -> None:
        from decimal import Decimal

        from utils.billing.finance import _as_float

        assert _as_float(True, 7.0) == pytest.approx(7.0)
        assert _as_float(Decimal("1.5")) == pytest.approx(1.5)
        assert _as_float("2.5") == pytest.approx(2.5)
        assert _as_float("nope", 3.0) == pytest.approx(3.0)

    def test_pricing_section_rejects_non_dict(self) -> None:
        from utils.billing.finance import _pricing_section, estimate_ocr_cost

        assert _pricing_section("not-a-dict") == {}
        with patch(
            "utils.billing.finance.pricing_config",
            return_value={"ocr": {"default_per_page": 2.0, "engines": "broken"}},
        ):
            assert estimate_ocr_cost(pages=2, engine="paddle") == pytest.approx(4.0)


@pytest.mark.unit
class TestGetUfaasClient:
    async def test_uses_finance_defaults_when_settings_empty(self) -> None:
        from utils.billing.finance import get_ufaas_client

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with (
            patch("utils.billing.finance.Settings.finance_base_url", None),
            patch("utils.billing.finance.Settings.finance_api_key", None),
            patch(
                "utils.billing.finance.httpx.AsyncClient",
                return_value=mock_client,
            ) as client_cls,
        ):
            async with get_ufaas_client() as client:
                assert client is mock_client

        kwargs = client_cls.call_args.kwargs
        assert kwargs["base_url"] == "https://getmirza.ir/api/saas/v1/"
        assert kwargs["headers"]["x-api-key"] == ""


@pytest.mark.unit
class TestMeterCostRetryRaise:
    async def test_raises_immediately_on_non_retryable_status(self) -> None:
        from utils.billing.finance import meter_cost

        request = httpx.Request("POST", "https://saas.example/usages")
        response = httpx.Response(400, request=request)
        error = httpx.HTTPStatusError("bad request", request=request, response=response)
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=error)

        with (
            patch("utils.billing.finance.Settings") as mock_settings,
            patch("utils.billing.finance.get_ufaas_client") as mock_get_client,
            pytest.raises(httpx.HTTPStatusError),
        ):
            mock_settings.finance_api_key = "test_key"
            mock_get_client.return_value.__aenter__ = AsyncMock(
                return_value=mock_client
            )
            mock_get_client.return_value.__aexit__ = AsyncMock(return_value=False)
            await meter_cost(
                "user_123",
                5.0,
                meta_data={"service": "ocr", "task_uid": "task-1"},
            )

        assert mock_client.post.await_count == 1


@pytest.mark.unit
class TestQuotaSchemaSpendable:
    def test_prefers_available_when_leftover_is_zero(self) -> None:
        """Postpaid preflight must use headroom, not leftover gift balance."""
        from utils.billing.saas import QuotaSchema

        quota = QuotaSchema(
            asset="coin",
            quota=Decimal("100"),
            available=Decimal("100"),
            leftover=Decimal("0"),
            remaining_headroom=Decimal("100"),
            billing_mode="postpaid",
        )
        assert quota.spendable() == Decimal("100")

    def test_falls_back_to_quota_when_available_omitted(self) -> None:
        from utils.billing.saas import QuotaSchema

        quota = QuotaSchema(asset="coin", quota=Decimal("12"))
        assert quota.spendable() == Decimal("12")
