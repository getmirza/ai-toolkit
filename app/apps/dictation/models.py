"""Beanie models for Mirza Qalam dictation."""

from typing import ClassVar

from fastapi_mongo_base.models import TenantUserEntity
from pymongo import ASCENDING, IndexModel

from .schemas import KeyboardDeviceSchema, KeyboardSyncSchema, VocabularySchema


class DictationVocabulary(VocabularySchema, TenantUserEntity):
    """Personal terms injected into Soniox context and the cleanup prompt."""

    class Settings:
        """One document per tenant/user."""

        name = "dictation_vocabulary"
        indexes: ClassVar[list[IndexModel]] = [
            *TenantUserEntity.Settings.indexes,
            IndexModel(
                [("tenant_id", ASCENDING), ("user_id", ASCENDING)],
                unique=True,
            ),
        ]


class DictationKeyboardSync(KeyboardSyncSchema, TenantUserEntity):
    """Keyboard pins and voice print kept on the account across installs."""

    class Settings:
        """One document per tenant/user."""

        name = "dictation_keyboard_sync"
        indexes: ClassVar[list[IndexModel]] = [
            *TenantUserEntity.Settings.indexes,
            IndexModel(
                [("tenant_id", ASCENDING), ("user_id", ASCENDING)],
                unique=True,
            ),
        ]


class KeyboardDevice(KeyboardDeviceSchema, TenantUserEntity):
    """Phone and app of each installation of an account, for support."""

    class Settings:
        """One document per tenant/user/installation."""

        name = "dictation_keyboard_device"
        indexes: ClassVar[list[IndexModel]] = [
            *TenantUserEntity.Settings.indexes,
            IndexModel(
                [
                    ("tenant_id", ASCENDING),
                    ("user_id", ASCENDING),
                    ("install_id", ASCENDING),
                ],
                unique=True,
            ),
        ]
