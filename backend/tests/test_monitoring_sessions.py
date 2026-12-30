import uuid
from collections.abc import Callable

from httpx import AsyncClient

from tests.utils import API, register_and_login

SESSIONS = f"{API}/monitoring-sessions"


async def test_sessions_require_authentication(client: AsyncClient) -> None:
    assert (await client.get(SESSIONS)).status_code == 401
    assert (await client.post(SESSIONS)).status_code == 401


async def test_starting_a_session_requires_csrf_token(client: AsyncClient) -> None:
    await register_and_login(client, "driver@example.com")

    response = await client.post(SESSIONS)

    assert response.status_code == 403
    assert (await client.get(SESSIONS)).json()["total"] == 0


async def test_session_lifecycle(client: AsyncClient) -> None:
    csrf_header = await register_and_login(client, "driver@example.com")

    started = await client.post(SESSIONS, headers=csrf_header)
    assert started.status_code == 201
    session = started.json()
    assert session["status"] == "active"
    assert session["started_at"] is not None
    assert session["ended_at"] is None

    fetched = await client.get(f"{SESSIONS}/{session['id']}")
    assert fetched.status_code == 200
    assert fetched.json() == session

    ended = await client.post(f"{SESSIONS}/{session['id']}/end", headers=csrf_header)
    assert ended.status_code == 200
    assert ended.json()["status"] == "completed"
    assert ended.json()["ended_at"] is not None

    ended_again = await client.post(f"{SESSIONS}/{session['id']}/end", headers=csrf_header)
    assert ended_again.status_code == 409
    assert ended_again.json()["error"]["code"] == "conflict"


async def test_history_is_paginated(client: AsyncClient) -> None:
    csrf_header = await register_and_login(client, "driver@example.com")
    created_ids = {(await client.post(SESSIONS, headers=csrf_header)).json()["id"] for _ in range(3)}

    first_page = (await client.get(SESSIONS, params={"limit": 2})).json()
    second_page = (await client.get(SESSIONS, params={"limit": 2, "offset": 2})).json()

    assert first_page["total"] == second_page["total"] == 3
    assert len(first_page["items"]) == 2
    assert len(second_page["items"]) == 1
    listed_ids = {item["id"] for item in first_page["items"] + second_page["items"]}
    assert listed_ids == created_ids

    assert (await client.get(SESSIONS, params={"limit": 0})).status_code == 422
    assert (await client.get(SESSIONS, params={"limit": 101})).status_code == 422


async def test_users_cannot_see_or_end_each_others_sessions(
    make_client: Callable[[], AsyncClient],
) -> None:
    alice, bob = make_client(), make_client()
    alice_csrf = await register_and_login(alice, "alice@example.com")
    bob_csrf = await register_and_login(bob, "bob@example.com")
    alice_session_id = (await alice.post(SESSIONS, headers=alice_csrf)).json()["id"]

    assert (await bob.get(f"{SESSIONS}/{alice_session_id}")).status_code == 404
    assert (await bob.post(f"{SESSIONS}/{alice_session_id}/end", headers=bob_csrf)).status_code == 404
    assert (await bob.get(SESSIONS)).json() == {"items": [], "total": 0, "limit": 20, "offset": 0}
    assert (await alice.get(f"{SESSIONS}/{alice_session_id}")).json()["status"] == "active"


async def test_unknown_or_malformed_session_id(client: AsyncClient) -> None:
    await register_and_login(client, "driver@example.com")

    assert (await client.get(f"{SESSIONS}/{uuid.uuid4()}")).status_code == 404
    assert (await client.get(f"{SESSIONS}/not-a-uuid")).status_code == 422
