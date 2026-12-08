"""Symmetric encryption for short-lived secrets kept in Redis.

Both the agent PII map and the RAG reverse map derive the same Fernet key from
``JWT_SECRET``: rotating the JWT secret also invalidates every stored map, which
is the desired failure mode (a map that cannot be decrypted is simply ignored).
"""

from __future__ import annotations

import base64
import hashlib

from cryptography.fernet import Fernet


def derive_key(secret: str) -> bytes:
    """Derive a Fernet-compatible key from an arbitrary secret string."""
    if not secret:
        raise ValueError("Encryption secret must not be empty")
    return base64.urlsafe_b64encode(hashlib.sha256(secret.encode("utf-8")).digest())


def build_fernet(secret: str) -> Fernet:
    """Build a Fernet instance bound to ``secret``."""
    return Fernet(derive_key(secret))
