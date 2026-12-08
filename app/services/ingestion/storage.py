"""S3-compatible object storage.

The application speaks plain S3, so the same code works with MinIO, LocalStack,
AWS S3 or any compatible provider. Only the endpoint and credentials change.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID

import aioboto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from app.core.config import Settings
from app.core.logging import get_logger

logger = get_logger(__name__)

_UNSAFE_CHARS = re.compile(r"[^\w.\-]+", re.UNICODE)
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")

CONTENT_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain; charset=utf-8",
}


class StorageError(Exception):
    """Object storage is unavailable or rejected the request.

    Messages are safe for logs; the API must map this to a generic 503.
    """


def sanitize_filename(name: str) -> str:
    """Reduce a user-supplied filename to a safe object-key component.

    Removes directories (``../``), control characters and everything outside
    ``[A-Za-z0-9_.-]``; Unicode letters are kept. The result is never empty.
    """
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    base = _CONTROL_CHARS.sub("", base)
    base = _UNSAFE_CHARS.sub("_", base)
    base = base.strip("._-")
    if not base:
        return "document"
    if len(base) > 120:
        stem, dot, suffix = base.rpartition(".")
        if dot and 0 < len(suffix) <= 10:
            base = f"{stem[: 120 - len(suffix) - 1]}.{suffix}"
        else:
            base = base[:120]
    return base


def build_object_key(
    *,
    tenant_id: UUID,
    document_group_id: UUID,
    version: int,
    filename: str,
) -> str:
    """Build the S3 key from validated UUIDs, never from a raw path."""
    return f"{tenant_id}/{document_group_id}/v{version}/{sanitize_filename(filename)}"


class ObjectStorage:
    """Thin async wrapper around aioboto3 with domain errors."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._session = aioboto3.Session()
        self._config = Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"},
            retries={"max_attempts": 3, "mode": "standard"},
        )

    @asynccontextmanager
    async def _client(self) -> AsyncIterator[Any]:
        async with self._session.client(
            "s3",
            endpoint_url=self._settings.s3_endpoint,
            aws_access_key_id=self._settings.s3_access_key,
            aws_secret_access_key=self._settings.s3_secret_key,
            region_name=self._settings.s3_region,
            config=self._config,
        ) as client:
            yield client

    @property
    def bucket(self) -> str:
        return self._settings.s3_bucket

    async def ensure_bucket(self) -> None:
        """Create the bucket if it does not exist yet (idempotent)."""
        async with self._client() as client:
            try:
                await client.head_bucket(Bucket=self.bucket)
                return
            except ClientError as exc:
                code = str(exc.response.get("Error", {}).get("Code", ""))
                if code not in {"404", "NoSuchBucket", "NotFound"}:
                    raise StorageError(f"Cannot access bucket: {code}") from exc
            except BotoCoreError as exc:
                raise StorageError("Object storage is unavailable") from exc
            try:
                await client.create_bucket(Bucket=self.bucket)
                logger.info("s3_bucket_created", extra={"bucket": self.bucket})
            except (ClientError, BotoCoreError) as exc:
                raise StorageError("Cannot create bucket") from exc

    async def put_object(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> None:
        async with self._client() as client:
            try:
                await client.put_object(
                    Bucket=self.bucket,
                    Key=key,
                    Body=data,
                    ContentType=content_type,
                )
            except (ClientError, BotoCoreError) as exc:
                raise StorageError("Cannot upload object") from exc

    async def get_object(self, key: str) -> bytes:
        async with self._client() as client:
            try:
                response = await client.get_object(Bucket=self.bucket, Key=key)
                body = response["Body"]
                try:
                    return await body.read()
                finally:
                    closed = body.close()
                    if inspect.isawaitable(closed):
                        await closed
            except (ClientError, BotoCoreError) as exc:
                raise StorageError("Cannot download object") from exc

    async def delete_object(self, key: str) -> None:
        async with self._client() as client:
            try:
                await client.delete_object(Bucket=self.bucket, Key=key)
            except (ClientError, BotoCoreError) as exc:
                raise StorageError("Cannot delete object") from exc

    async def presigned_url(self, key: str, *, expires_in: int = 3600) -> str:
        async with self._client() as client:
            try:
                return await client.generate_presigned_url(
                    "get_object",
                    Params={"Bucket": self.bucket, "Key": key},
                    ExpiresIn=expires_in,
                )
            except (ClientError, BotoCoreError) as exc:
                raise StorageError("Cannot sign object URL") from exc
