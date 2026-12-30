"""User registration and credential checks."""

import uuid

from fastapi.concurrency import run_in_threadpool
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import ConflictError, InvalidCredentialsError
from app.core.security import dummy_password_hash, hash_password, verify_password
from app.models.user import User
from app.schemas.auth import UserCreate

_EMAIL_TAKEN = "An account with this email already exists"


async def get_user_by_id(db: AsyncSession, user_id: uuid.UUID) -> User | None:
    return await db.get(User, user_id)


async def get_user_by_email(db: AsyncSession, email: str) -> User | None:
    return await db.scalar(select(User).where(User.email == email))


async def register_user(db: AsyncSession, payload: UserCreate) -> User:
    if await get_user_by_email(db, payload.email) is not None:
        raise ConflictError(_EMAIL_TAKEN)

    # Argon2 is deliberately slow and CPU-bound, so it runs in a worker thread
    # instead of blocking the event loop for every other request.
    hashed_password = await run_in_threadpool(hash_password, payload.password)
    user = User(email=payload.email, hashed_password=hashed_password, full_name=payload.full_name)
    db.add(user)
    try:
        await db.commit()
    except IntegrityError as exc:
        # Two concurrent registrations can both pass the check above; the
        # unique index on users.email is the final arbiter.
        await db.rollback()
        raise ConflictError(_EMAIL_TAKEN) from exc
    await db.refresh(user)
    return user


async def authenticate_user(db: AsyncSession, email: str, password: str) -> User:
    user = await get_user_by_email(db, email)
    stored_hash = user.hashed_password if user else dummy_password_hash()
    password_ok = await run_in_threadpool(verify_password, password, stored_hash)

    # One generic error for every failure, so responses do not reveal which
    # emails are registered or which accounts are disabled.
    if user is None or not password_ok or not user.is_active:
        raise InvalidCredentialsError()
    return user
