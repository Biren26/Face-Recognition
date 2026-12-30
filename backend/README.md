# DriveSafe AI — Backend

FastAPI service for the DriveSafe AI driver-monitoring prototype. Phase 1 provides
the foundation only: configuration, async PostgreSQL access, migrations,
authentication, user-owned monitoring sessions, health checks, logging and tests.
There is no ML inference or WebSocket processing yet.

## Requirements

- Python 3.13 or newer (tested on 3.14.4, Linux).
- A [Neon](https://neon.tech) PostgreSQL database.

## Setup

All commands run from the `backend/` directory.

### Linux

The project lives on a shared NTFS drive, so the virtual environment is kept in
the home directory instead of inside the project.

```bash
python3 -m venv ~/.venvs/drivesafe-backend
source ~/.venvs/drivesafe-backend/bin/activate
pip install -r requirements-dev.txt
```

### Windows

A virtual environment built on one operating system cannot be used on the other.
The existing `backend\.venv` is Windows-only; install the dependencies into it:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

The pinned versions have only been tested on Linux so far.

### Configuration

```bash
cp .env.example .env
python -c "import secrets; print(secrets.token_urlsafe(64))"   # value for SECRET_KEY
```

Edit `.env`:

- `DATABASE_URL`: paste the connection string from the Neon dashboard unchanged.
- `SECRET_KEY`: paste the generated value.

`.env` is git-ignored. Never commit it or share its contents.

## Database migrations

```bash
alembic upgrade head      # apply all migrations
alembic current           # show the applied revision
alembic downgrade -1      # undo the latest migration
```

After changing a model, generate a migration against PostgreSQL and review it
before applying:

```bash
alembic revision --autogenerate -m "describe the change"
```

Always read the generated file. Autogenerate copies server defaults in the
dialect of the database it ran against, so a migration generated against SQLite
can contain SQL that PostgreSQL rejects.

## Run

```bash
uvicorn app.main:app --reload
```

- API root: <http://127.0.0.1:8000/api/v1>
- Interactive docs: <http://127.0.0.1:8000/docs> (disabled when `ENVIRONMENT=production`)
- Liveness: `GET /api/v1/health`
- Database readiness: `GET /api/v1/health/db`

## Tests

```bash
pytest
```

Tests run against an in-memory SQLite database and ignore `.env`, so they need no
network access and cannot touch the Neon database.

To run the same tests against PostgreSQL, point `TEST_DATABASE_URL` at a
**throwaway** database or Neon branch. The tests create and drop every table.

```bash
TEST_DATABASE_URL="postgresql://..." pytest
```

## API overview

| Method | Path | Auth | Purpose |
| --- | --- | --- | --- |
| GET | `/api/v1/health` | none | Liveness check |
| GET | `/api/v1/health/db` | none | Database readiness check |
| POST | `/api/v1/auth/register` | none | Create an account |
| POST | `/api/v1/auth/login` | none | Set the session cookie, return the CSRF token |
| POST | `/api/v1/auth/logout` | cookie + CSRF | Clear the session cookie |
| GET | `/api/v1/auth/me` | cookie | Current user |
| GET | `/api/v1/auth/csrf` | cookie | CSRF token of the current session |
| POST | `/api/v1/monitoring-sessions` | cookie + CSRF | Start a monitoring session |
| GET | `/api/v1/monitoring-sessions` | cookie | Own session history (`limit`, `offset`) |
| GET | `/api/v1/monitoring-sessions/{id}` | cookie | One own session |
| POST | `/api/v1/monitoring-sessions/{id}/end` | cookie + CSRF | End an active session |

Errors always have the shape
`{"error": {"code": "...", "message": "...", "details": ...}}`.
If the database cannot be reached, endpoints that need it return `503`.

## Authentication model

- Passwords are hashed with Argon2id (`pwdlib`). Plain passwords are never stored or logged.
- Login issues a signed JWT (`PyJWT`) in an **HTTP-only cookie**, so JavaScript
  cannot read it.
- The JWT carries a random CSRF token. Login returns that token in the response
  body, and the client must send it in the `X-CSRF-Token` header on every
  `POST`, `PUT`, `PATCH` and `DELETE` request. After a page reload the client
  fetches it again from `GET /auth/csrf`.
- Tokens are stateless and expire after `ACCESS_TOKEN_EXPIRE_MINUTES`. Logout
  clears the cookie in the browser; a copied token stays valid until it expires.

To try protected `POST` endpoints in the interactive docs: call `/auth/login`,
copy `csrf_token` from the response, click **Authorize** and paste it into
`APIKeyHeader`.

## Layout

```
app/
  main.py          Application factory, middleware, router registration
  api/deps.py      Database session and current-user dependencies
  api/routes/      HTTP endpoints (health, auth, monitoring sessions)
  core/            Settings, security, logging, middleware, error handling
  db/              Declarative base, async engine, session dependency
  models/          SQLAlchemy ORM models
  schemas/         Pydantic request and response models
  services/        Business logic used by the routes
alembic/           Migration environment and versions
tests/             Pytest suite
```
