"""SaaS schema definitions for usage, quota, and bundle management."""

from decimal import Decimal
from typing import Self

from fastapi_mongo_base.schemas import TenantUserEntitySchema
from fastapi_mongo_base.utils.bsontools import decimal_amount
from pydantic import BaseModel, ConfigDict, field_validator, model_validator


class MissingUsageOwnerError(ValueError):
    """Raised when a usage record has no user or enrollment owner."""


class InvalidUsageAmountError(ValueError):
    """Raised when a usage amount is not positive."""


class MissingQuotaError(ValueError):
    """Raised when a bundle quota cannot be normalized."""


class MissingAmountError(ValueError):
    """Raised when a usage amount cannot be normalized."""


class Bundle(BaseModel):
    """Represents a resource bundle with asset and quota information."""

    asset: str
    quota: Decimal
    unit: str | None = None

    model_config = ConfigDict(allow_inf_nan=True)

    @field_validator("quota", mode="before")
    @classmethod
    def validate_quota(cls, value: Decimal) -> Decimal:
        """
        Validate and normalize the quota amount.

        Args:
            value: Raw quota value.

        Returns:
            Normalized Decimal amount.
        """
        amount = decimal_amount(value)
        if amount is None:
            error = MissingQuotaError("quota is required")
            raise error
        return amount


class UsageConsumption(BaseModel):
    """Represents a usage consumption record with enrollment and amount."""

    enrollment_id: str
    amount: Decimal
    leftover_bundles: list[Bundle] = []

    @field_validator("amount", mode="before")
    @classmethod
    def validate_amount(cls, value: Decimal) -> Decimal:
        """
        Validate and normalize the consumption amount.

        Args:
            value: Raw amount value.

        Returns:
            Normalized Decimal amount.
        """
        amount = decimal_amount(value)
        if amount is None:
            error = MissingAmountError("amount is required")
            raise error
        return amount


class UsageCreateSchema(BaseModel):
    """Schema for creating a new usage record."""

    user_id: str | None = None
    workspace_id: str | None = None
    enrollment_id: str | None = None
    asset: str
    amount: Decimal = Decimal(1)
    variant: str | None = None
    meta_data: dict | None = None
    idempotency_key: str | None = None
    # A usage that is a part of a saas operation (a dictation whose live
    # link saas ran): saas charges only the units no part has paid yet.
    operation_key: str | None = None
    operation_asset: str | None = None
    units: Decimal | None = None
    units_amount: Decimal | None = None

    @model_validator(mode="after")
    def validate_enrollment_id(self) -> Self:
        """
        Validate that either user_id or enrollment_id is provided.

        Returns:
            The validated schema instance.

        Raises:
            ValueError: If neither user_id nor enrollment_id is provided.
        """
        if not self.user_id and not self.enrollment_id:
            error = MissingUsageOwnerError(
                "Either user_id or enrollment_id must be provided"
            )
            raise error
        return self

    @field_validator("amount")
    @classmethod
    def validate_amount(cls, value: Decimal) -> Decimal:
        """
        Validate that the amount is positive.

        Args:
            value: Amount to validate.

        Returns:
            The validated amount.

        Raises:
            ValueError: If amount is not greater than 0.
        """
        if value <= 0:
            error = InvalidUsageAmountError("Amount must be greater than 0")
            raise error
        return value


class UsageSchema(TenantUserEntitySchema):
    """Schema representing a usage record with consumption details."""

    consumptions: list[UsageConsumption]
    asset: str
    amount: Decimal
    variant: str | None = None
    workspace_id: str | None = None
    idempotency_key: str | None = None

    @classmethod
    def search_exclude_set(cls) -> list[str]:
        """
        Return the set of fields to exclude from search results.

        Returns:
            List of field names to exclude.
        """
        return list({*super().search_field_set(), "consumptions"})

    @field_validator("amount", mode="before")
    @classmethod
    def validate_amount(cls, value: Decimal) -> Decimal:
        """
        Validate and normalize the usage amount.

        Args:
            value: Raw amount value.

        Returns:
            Normalized Decimal amount.
        """
        amount = decimal_amount(value)
        if amount is None:
            error = MissingAmountError("amount is required")
            raise error
        return amount


class QuotaSchema(BaseModel):
    """Schema representing a user's quota / billing snapshot from SaaS."""

    user_id: str | None = None
    workspace_id: str | None = None
    asset: str
    quota: Decimal
    available: Decimal | None = None
    leftover: Decimal | None = None
    credit_limit: Decimal | None = None
    outstanding_debt: Decimal | None = None
    remaining_headroom: Decimal | None = None
    billing_mode: str | None = None
    unit: str | None = None
    variant: str | None = None
    overdue: bool = False
    _quota: Decimal | None = None

    model_config = ConfigDict(allow_inf_nan=True)

    def spendable(self) -> Decimal:
        """Amount allowed for preflight checks (prefers explicit `available`)."""
        # saas refuses every usage while debt is overdue, so nothing is
        # spendable; older saas still reported the leftover as available.
        if self.overdue:
            return Decimal(0)
        if self.available is not None:
            return self.available
        return self.quota
