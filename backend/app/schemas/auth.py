import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

PASSWORD_MIN_LENGTH = 8
# An upper bound stops attackers from forcing the server to hash huge inputs.
PASSWORD_MAX_LENGTH = 128


def _normalise_email(value: str) -> str:
    return value.strip().lower()


class UserCreate(BaseModel):
    email: EmailStr
    password: str = Field(min_length=PASSWORD_MIN_LENGTH, max_length=PASSWORD_MAX_LENGTH)
    full_name: str | None = Field(default=None, min_length=1, max_length=100)

    _lowercase_email = field_validator("email")(_normalise_email)

    @field_validator("password")
    @classmethod
    def _require_letter_and_number(cls, value: str) -> str:
        if not any(char.isalpha() for char in value) or not any(char.isdigit() for char in value):
            raise ValueError("Password must contain at least one letter and one number")
        return value


class LoginRequest(BaseModel):
    email: EmailStr
    # No strength rules here: login must accept whatever was valid at registration.
    password: str = Field(min_length=1, max_length=PASSWORD_MAX_LENGTH)

    _lowercase_email = field_validator("email")(_normalise_email)


class UserRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    email: EmailStr
    full_name: str | None
    is_active: bool
    created_at: datetime


class LoginResponse(BaseModel):
    user: UserRead
    csrf_token: str


class CsrfTokenResponse(BaseModel):
    csrf_token: str
