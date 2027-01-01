"""GET /api/profiles coalesces a poll burst before AnyIO threadpool admission (#105179)."""
import asyncio
import threading
from functools import wraps

import pytest


async def wait_until(predicate):
    async with asyncio.timeout(3):
        while not predicate():
            await asyncio.sleep(0.005)


def async_test(fn):
    @wraps(fn)
    def run(*args, **kwargs):
        return asyncio.run(fn(*args, **kwargs))
    return run


@async_test
async def test_profiles_burst_leaves_threadpool_status_responsive(monkeypatch):
    import anyio.to_thread
    import httpx
    from fastapi import FastAPI
    from hermes_cli import profiles as profiles_mod
    from hermes_cli.web_routers import profiles
    from starlette.concurrency import run_in_threadpool
    release = threading.Event()
    calls = []

    def slow_profiles(**_kwargs):  # the router passes ``lazy_skill_count=True``
        calls.append(1)
        assert release.wait(3)
        return ["example"]

    monkeypatch.setattr(profiles_mod, "list_profiles", slow_profiles)
    monkeypatch.setattr(profiles, "_profile_to_dict", lambda p: {"name": p})
    monkeypatch.setattr(profiles, "run_in_threadpool", run_in_threadpool)
    app = FastAPI()
    app.include_router(profiles.router)

    @app.get("/api/status")
    def status():
        return {"ok": True}

    limiter = anyio.to_thread.current_default_thread_limiter()
    previous = limiter.total_tokens
    limiter.total_tokens = 2
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            tasks = [asyncio.create_task(client.get("/api/profiles")) for _ in range(12)]
            try:
                await wait_until(lambda: calls)
                await asyncio.sleep(0.05)
                response = await asyncio.wait_for(client.get("/api/status"), 0.5)
                assert response.status_code == 200
                assert response.json() == {"ok": True}
                assert calls == [1]
                assert limiter.borrowed_tokens == 1
            finally:
                release.set()
                responses = await asyncio.gather(*tasks)
            assert all(r.status_code == 200 for r in responses)
            assert all(r.json() == {"profiles": [{"name": "example"}], "locate_sessions": True, "unfinished_deletes": []} for r in responses)
    finally:
        limiter.total_tokens = previous


@pytest.mark.parametrize(
    "path",
    [
        "/api/profiles/projects/tree",
        "/api/profiles/sessions/sidebar",
        "/api/profiles/sessions",
    ],
)
@async_test
async def test_multi_profile_routes_burst_leaves_threadpool_status_responsive(monkeypatch, tmp_path, path):
    import anyio.to_thread
    import httpx
    from fastapi import FastAPI
    from hermes_cli.web_routers import profiles
    from starlette.concurrency import run_in_threadpool

    release = threading.Event()
    calls = []
    home = tmp_path / "default"
    home.mkdir()
    (home / "state.db").write_bytes(b"placeholder")

    def slow_read_profile_db(name, _home, errors, fn):
        calls.append(name)
        assert release.wait(3)
        if errors is not None:
            errors.append({"profile": name, "error": "simulated schema skew"})

    monkeypatch.setattr(profiles, "_SIDEBAR_CACHE_TTL_SECONDS", 5.0)
    profiles._sidebar_profile_cache_clear()
    for _fn in (profiles.get_profiles_projects_tree, profiles.get_profiles_sessions_sidebar):
        _fn._cache_clear()  # type: ignore[attr-defined]
    monkeypatch.setattr(profiles, "_profile_targets", lambda _op: [("default", home)])
    monkeypatch.setattr(profiles, "_scoped_profile_targets", lambda _op, _p=None: [("default", home)])
    monkeypatch.setattr(profiles, "_read_profile_db", slow_read_profile_db)
    monkeypatch.setattr(profiles, "run_in_threadpool", run_in_threadpool)

    app = FastAPI()
    app.include_router(profiles.sessions_router)

    @app.get("/api/status")
    def status():
        return {"ok": True}

    limiter = anyio.to_thread.current_default_thread_limiter()
    previous = limiter.total_tokens
    limiter.total_tokens = 2
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            tasks = [asyncio.create_task(client.get(path)) for _ in range(12)]
            try:
                await wait_until(lambda: calls)
                await asyncio.sleep(0.05)
                response = await asyncio.wait_for(client.get("/api/status"), 0.5)
                assert response.status_code == 200
                assert response.json() == {"ok": True}
                assert calls == ["default"]
                assert limiter.borrowed_tokens == 1
            finally:
                release.set()
                responses = await asyncio.gather(*tasks)
            assert all(r.status_code == 200 for r in responses)
    finally:
        limiter.total_tokens = previous
        profiles._sidebar_profile_cache_clear()
        for _fn in (profiles.get_profiles_projects_tree, profiles.get_profiles_sessions_sidebar):
            _fn._cache_clear()  # type: ignore[attr-defined]


@async_test
async def test_profiles_sessions_preserves_query_validation_and_projects_tree_per_profile_cache(monkeypatch, tmp_path):
    import httpx
    from fastapi import FastAPI
    from hermes_cli.web_routers import profiles
    from tui_gateway import server as gateway_server

    app = FastAPI()
    app.include_router(profiles.sessions_router)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        r_over = await client.get("/api/profiles/sessions?limit=501")
        assert r_over.status_code == 422
        r_neg_offset = await client.get("/api/profiles/sessions?offset=-1")
        assert r_neg_offset.status_code == 422

    # Per-profile cache in projects/tree: healthy profile stays cached even when a sibling profile fails.
    healthy_home = tmp_path / "default"
    broken_home = tmp_path / "fleet-control"
    healthy_home.mkdir()
    broken_home.mkdir()
    (healthy_home / "state.db").write_bytes(b"healthy-v1")
    (broken_home / "state.db").write_bytes(b"broken-v1")

    scan_counts = {"default": 0, "fleet-control": 0}
    broken_healed = False

    def fake_read_profile_db(name, _home, errors, fn):
        scan_counts[name] += 1
        if name == "fleet-control" and not broken_healed:
            errors.append({"profile": name, "error": "no such column: project_id"})
            return None
        return fn(object())

    def fake_build_tree(_db, **_kwargs):
        return ({"projects": [{"id": "__no_project__", "lastActive": 10, "repos": [], "previewSessions": []}],
                 "scoped_session_ids": ["s1"]}, None)

    monkeypatch.setattr(profiles, "_SIDEBAR_CACHE_TTL_SECONDS", 5.0)
    profiles._sidebar_profile_cache_clear()
    for _fn in (profiles.get_profiles_projects_tree, profiles.get_profiles_sessions_sidebar):
        _fn._cache_clear()  # type: ignore[attr-defined]
    monkeypatch.setattr(
        profiles, "_scoped_profile_targets",
        lambda _op, _p=None: [("default", healthy_home), ("fleet-control", broken_home)],
    )
    monkeypatch.setattr(profiles, "_read_profile_db", fake_read_profile_db)
    monkeypatch.setattr(gateway_server, "_build_project_tree", fake_build_tree)
    try:
        r1 = profiles.get_profiles_projects_tree()
        assert len(r1["errors"]) == 1
        assert scan_counts == {"default": 1, "fleet-control": 1}

        # Second call while fleet-control still fails: healthy profile MUST hit per-profile cache (0 extra scans).
        r2 = profiles.get_profiles_projects_tree()
        assert len(r2["errors"]) == 1
        assert scan_counts == {"default": 1, "fleet-control": 2}

        # Once fleet-control heals, next call recovers immediately without waiting for TTL.
        broken_healed = True
        r3 = profiles.get_profiles_projects_tree()
        assert r3["errors"] == []
        assert scan_counts == {"default": 1, "fleet-control": 3}

        # Mutating projects.db invalidates the healthy profile's cached project tree immediately.
        (healthy_home / "projects.db").write_bytes(b"projects-v2")
        r4 = profiles.get_profiles_projects_tree(preview_limit=4)
        assert r4["errors"] == []
        assert scan_counts["default"] == 2
    finally:
        profiles._sidebar_profile_cache_clear()
        for _fn in (profiles.get_profiles_projects_tree, profiles.get_profiles_sessions_sidebar):
            _fn._cache_clear()  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "path",
    [
        "/api/profiles/projects/tree",
        "/api/profiles/sessions/sidebar",
    ],
)
@async_test
async def test_warm_ttl_hit_bypasses_threadpool_and_honors_fingerprint_and_etag(monkeypatch, tmp_path, path):
    import httpx
    from fastapi import FastAPI
    from hermes_cli.web_routers import profiles
    from starlette.concurrency import run_in_threadpool

    home = tmp_path / "default"
    home.mkdir()
    db_file = home / "state.db"
    db_file.write_bytes(b"placeholder-v1")
    threadpool_calls = []

    async def counting_threadpool(fn, *args, **kwargs):
        threadpool_calls.append(1)
        return await run_in_threadpool(fn, *args, **kwargs)

    monkeypatch.setattr(profiles, "_SIDEBAR_CACHE_TTL_SECONDS", 30.0)
    profiles._sidebar_profile_cache_clear()
    for _fn in (profiles.get_profiles_projects_tree, profiles.get_profiles_sessions_sidebar):
        _fn._cache_clear()  # type: ignore[attr-defined]
    monkeypatch.setattr(profiles, "_profile_targets", lambda _op: [("default", home)])
    monkeypatch.setattr(profiles, "_scoped_profile_targets", lambda _op, _p=None: [("default", home)])
    monkeypatch.setattr(profiles, "_read_profile_db", lambda _n, _h, _e, _fn: None)
    monkeypatch.setattr(profiles, "run_in_threadpool", counting_threadpool)

    app = FastAPI()
    app.include_router(profiles.sessions_router)

    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            r1 = await client.get(path)
            assert r1.status_code == 200
            assert len(threadpool_calls) == 1

            # Second request within TTL must answer directly on the event loop (0 extra threadpool calls).
            r2 = await client.get(path)
            assert r2.status_code == 200
            assert len(threadpool_calls) == 1

            # Conditional ETag / If-None-Match (#165247) stays intact on the async fast path.
            etag = r2.headers.get("etag")
            if etag:
                r3 = await client.get(path, headers={"If-None-Match": etag})
                assert r3.status_code == 304
                assert len(threadpool_calls) == 1

            # Mutating state.db within TTL invalidates the event-loop fast path immediately via fingerprint.
            db_file.write_bytes(b"placeholder-v2-mutated")
            r4 = await client.get(path)
            assert r4.status_code == 200
            assert len(threadpool_calls) == 2
    finally:
        profiles._sidebar_profile_cache_clear()
        for _fn in (profiles.get_profiles_projects_tree, profiles.get_profiles_sessions_sidebar):
            _fn._cache_clear()  # type: ignore[attr-defined]
