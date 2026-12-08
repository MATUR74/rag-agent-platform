"""Live S3 roundtrip (LocalStack/MinIO). Enabled with S3_INTEGRATION=1."""

from __future__ import annotations

import os
from uuid import uuid4

import pytest
from app.core.config import get_settings
from app.services.ingestion.storage import ObjectStorage

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("S3_INTEGRATION") != "1",
        reason="set S3_INTEGRATION=1 with a running S3 endpoint",
    ),
]


async def test_s3_roundtrip_and_presigned_url() -> None:
    storage = ObjectStorage(get_settings())
    await storage.ensure_bucket()
    key = f"tests/{uuid4()}.txt"
    payload = "проверка S3".encode()
    try:
        await storage.put_object(key, payload, content_type="text/plain")
        assert await storage.get_object(key) == payload
        url = await storage.presigned_url(key, expires_in=60)
        assert url.startswith("http")
    finally:
        await storage.delete_object(key)
