"""Password hashing and JWT access tokens."""

import secrets
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import lru_cache

import jwt
from pwdlib import PasswordHash

from app.core.config import get_settings

settings = get_settings()

# Argon2id with pwdlib's recommended parameters.
_password_hash = PasswordHash.recommended()


class TokenError(Exception):
    """The access token is missing required claims, malformed, expired or forged."""


@dataclass(frozen=True, slots=True)
class TokenPayload:
    user_id: uuid.UUID
    csrf_token: str


def hash_password(password: str) -> str:
    return _password_hash.hash(password)


def verify_password(password: str, hashed_password: str) -> bool:
    return _password_hash.verify(password, hashed_password)


@lru_cache
def dummy_password_hash() -> str:
    """A valid hash to verify against when the account does not exist.

    Spending the same time on unknown emails as on wrong passwords stops an
    attacker from discovering registered emails by measuring response time.
    """
    return hash_password(secrets.token_urlsafe(16))


def generate_csrf_token() -> str:
    return secrets.token_urlsafe(32)


def create_access_token(
    user_id: uuid.UUID, csrf_token: str, expires_delta: timedelta | None = None
) -> str:
    now = datetime.now(UTC)
    lifetime = expires_delta or timedelta(minutes=settings.access_token_expire_minutes)
    claims = {"sub": str(user_id), "csrf": csrf_token, "iat": now, "exp": now + lifetime}
    return jwt.encode(
        claims, settings.secret_key.get_secret_value(), algorithm=settings.jwt_algorithm
    )


def decode_access_token(token: str) -> TokenPayload:
    try:
        claims = jwt.decode(
            token,
            settings.secret_key.get_secret_value(),
            # Pinning the algorithm prevents algorithm-substitution attacks.
            algorithms=[settings.jwt_algorithm],
            options={"require": ["sub", "csrf", "iat", "exp"]},
        )
        return TokenPayload(user_id=uuid.UUID(claims["sub"]), csrf_token=str(claims["csrf"]))
    except (jwt.PyJWTError, ValueError) as exc:
        raise TokenError(str(exc)) from exc
