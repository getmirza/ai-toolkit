"""Tests for SaaS usage schema validators."""

from decimal import Decimal

import pytest
from pydantic import ValidationError

from utils.billing.saas import Bundle, UsageConsumption, UsageCreateSchema, UsageSchema


def test_bundle_rejects_missing_quota() -> None:
    with pytest.raises(ValidationError):
        Bundle(asset="ocr", quota=None)


def test_consumption_rejects_missing_amount() -> None:
    with pytest.raises(ValidationError):
        UsageConsumption(enrollment_id="e1", amount=None)


def test_usage_create_requires_owner() -> None:
    with pytest.raises(ValidationError):
        UsageCreateSchema(asset="ocr")


def test_usage_create_rejects_non_positive_amount() -> None:
    with pytest.raises(ValidationError):
        UsageCreateSchema(user_id="u1", asset="ocr", amount=Decimal("0"))


def test_usage_schema_normalizes_amount() -> None:
    usage = UsageSchema(
        tenant_id="t1",
        user_id="u1",
        consumptions=[],
        asset="ocr",
        amount="2",
    )
    assert usage.amount == Decimal("2")


def test_usage_schema_search_exclude_includes_consumptions() -> None:
    assert "consumptions" in UsageSchema.search_exclude_set()
