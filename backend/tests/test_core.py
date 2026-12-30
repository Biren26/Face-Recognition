import uuid
from datetime import UTC, datetime, timedelta

import jwt
import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.core.security import (
    TokenError,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from app.db.session import prepare_database_url

SECRET = "x" * 32


def make_settings(**overrides: object) -> Settings:
    values = {"database_url": "sqlite+aiosqlite:///:memory:", "secret_key": SECRET, **overrides}
    return Settings(_env_file=None, **values)


def test_password_hash_is_salted_and_verifiable() -> None:
    first, second = hash_password("correct-horse-1"), hash_password("correct-horse-1")

    assert first != second
    assert verify_password("correct-horse-1", first)
    assert not verify_password("wrong-horse-1", first)


def test_access_token_round_trip() -> None:
    user_id = uuid.uuid4()

    payload = decode_access_token(create_access_token(user_id, "csrf-value"))

    assert payload.user_id == user_id
    assert payload.csrf_token == "csrf-value"


def _forged_token(key: str, algorithm: str | None, **claim_overrides: object) -> str:
    now = datetime.now(UTC)
    claims = {
        "sub": str(uuid.uuid4()),
        "csrf": "csrf",
        "iat": now,
        "exp": now + timedelta(minutes=5),
        **claim_overrides,
    }
    claims = {name: value for name, value in claims.items() if value is not None}
    return jwt.encode(claims, key, algorithm=algorithm)


@pytest.mark.parametrize(
    "token_factory",
    [
        lambda: create_access_token(uuid.uuid4(), "csrf", expires_delta=timedelta(seconds=-1)),
        lambda: _forged_token("another-secret-key-of-sufficient-length-000", "HS256"),
        lambda: _forged_token("", "none"),
        lambda: create_access_token(uuid.uuid4(), "csrf")[:-4] + "AAAA",
    ],
    ids=["expired", "wrong-key", "alg-none", "tampered-signature"],
)
def test_untrustworthy_tokens_are_rejected(token_factory) -> None:
    with pytest.raises(TokenError):
        decode_access_token(token_factory())


def test_neon_url_is_converted_for_asyncpg() -> None:
    url, connect_args = prepare_database_url(
        "postgresql://alice:s3cr%40t@ep-cool-1234-pooler.us-east-2.aws.neon.tech/drivesafe"
        "?sslmode=require&channel_binding=require"
    )

    assert url.drivername == "postgresql+asyncpg"
    assert url.username == "alice"
    assert url.password == "s3cr@t"
    assert url.host == "ep-cool-1234-pooler.us-east-2.aws.neon.tech"
    assert url.database == "drivesafe"
    assert dict(url.query) == {}
    assert connect_args == {"ssl": "require"}


def test_non_postgres_url_is_left_unchanged() -> None:
    url, connect_args = prepare_database_url("sqlite+aiosqlite:///:memory:")

    assert url.drivername == "sqlite+aiosqlite"
    assert connect_args == {}


def test_cors_origins_parse_from_comma_separated_string() -> None:
    settings = make_settings(cors_origins="http://localhost:3000, https://app.example.com/")

    assert settings.cors_origins == ["http://localhost:3000", "https://app.example.com"]


def test_cookies_are_secure_by_default_only_in_production() -> None:
    assert make_settings(environment="production").secure_cookies is True
    assert make_settings(environment="development").secure_cookies is False


@pytest.mark.parametrize(
    "overrides",
    [
        {"secret_key": "too-short"},
        {"cors_origins": "*"},
        {"environment": "production", "cookie_secure": False},
        {"cookie_samesite": "none", "cookie_secure": False},
    ],
    ids=["short-secret", "wildcard-cors", "insecure-production-cookie", "samesite-none-insecure"],
)
def test_insecure_settings_are_rejected(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        make_settings(**overrides)
