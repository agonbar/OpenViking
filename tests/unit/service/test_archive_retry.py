# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from openviking.service.session.archive_retry import (
    ArchiveRetryScheduler,
    is_retry_due,
    is_transient_failure,
)
from openviking.session.archive_store import ArchiveState
from openviking_cli.utils.config.memory_config import ArchiveRetryConfig, MemoryConfig

NOW = datetime.now(timezone.utc)


def _failed(error: str, *, stage: str = "memory_extraction", age_seconds: float = 7200) -> dict:
    return {
        "stage": stage,
        "error": error,
        "failed_at": (NOW - timedelta(seconds=age_seconds)).isoformat(),
    }


def test_archive_retry_is_disabled_by_default():
    config = MemoryConfig().archive_retry
    assert config.enabled is False
    assert config.max_attempts >= 1


@pytest.mark.parametrize(
    "error",
    [
        "Error code: 429 - {'error': {'message': 'No deployments available'}}",
        "Error code: 503 - litellm.ServiceUnavailableError",
        "Error code: 502 - Bad Gateway",
        "Error code: 504 - Gateway Timeout",
        "Request timed out.",
        "TimeoutError",
    ],
)
def test_transient_model_errors_are_retryable(error):
    assert is_transient_failure(_failed(error))


@pytest.mark.parametrize(
    "failed",
    [
        _failed("Memory extraction aborted: Response was cut off by the output-token budget"),
        _failed("Error code: 400 - bad request"),
        _failed("Error code: 503 - unavailable", stage="archive_overview"),
        _failed("cancelled by user"),
        {},
    ],
)
def test_other_failures_are_not_retryable(failed):
    assert not is_transient_failure(failed)


def test_retry_backoff_doubles_with_each_attempt():
    failed = _failed("Error code: 429", age_seconds=700)
    assert is_retry_due(failed, 0, NOW, 600)
    assert not is_retry_due(failed, 1, NOW, 600)
    assert is_retry_due(_failed("Error code: 429", age_seconds=1300), 1, NOW, 600)
    assert not is_retry_due(_failed("Error code: 429", age_seconds=1300), 2, NOW, 600)


def test_retry_due_when_failure_time_is_missing():
    assert is_retry_due({"stage": "memory_extraction"}, 3, NOW, 600)


def _state(archive_id: str, failed: dict) -> ArchiveState:
    return ArchiveState(
        archive_id=archive_id,
        archive_uri=f"viking://session/u/s1/history/{archive_id}",
        index=int(archive_id.split("_")[1]),
        state="failed",
        failed=failed,
    )


class _FakeSession:
    def __init__(self, states, result=None):
        self._states = states
        self.result = result or {"status": "accepted"}
        self.retried: list[tuple[str, str]] = []

    async def list_failed_archives(self):
        return self._states

    async def archive_messages_sha256(self, archive_id):
        return f"hash-{archive_id}"


class _FakeVikingFS:
    def __init__(self, attempts: dict[str, int]):
        self._attempts = attempts

    async def ls(self, uri, *, show_all_hidden=False, ctx=None):
        assert show_all_hidden
        count = self._attempts.get(uri.rsplit("/", 1)[1], 0)
        return [{"name": "messages.jsonl"}, {"name": ".failed.json"}] + [
            {"name": f".failure-before-task{i}.json"} for i in range(count)
        ]


def _scheduler(session, attempts=None, **config):
    async def retry_archive(session_id, archive_id, ctx, *, expected_messages_sha256):
        assert session_id == "s1" and ctx.user.user_id == "user1"
        session.retried.append((archive_id, expected_messages_sha256))
        return session.result

    service = SimpleNamespace(
        viking_fs=_FakeVikingFS(attempts or {}),
        open=_open(session),
        retry_archive=retry_archive,
    )
    scheduler = ArchiveRetryScheduler(
        service, ArchiveRetryConfig(enabled=True, **config), check_interval=1
    )

    async def paths(_agfs):
        yield "/local/acct/user/user1/sessions/s1/.meta.json"

    scheduler._iter_session_meta_paths = paths
    scheduler._get_agfs_client = lambda: None
    scheduler._pace_scan_read = _noop
    return scheduler


def _open(session):
    async def open_session(session_id, ctx):
        assert session_id == "s1"
        assert ctx.account_id == "acct" and ctx.user.user_id == "user1"
        return session

    return open_session


async def _noop():
    return None


@pytest.mark.asyncio
async def test_sweep_retries_only_due_transient_archives_within_attempt_limit():
    old = _failed("Error code: 503 - unavailable", age_seconds=10_000)
    session = _FakeSession(
        [
            _state("archive_001", old),
            _state("archive_002", _failed("Response was cut off by the output-token budget")),
            _state("archive_003", old),
            _state("archive_004", _failed("Error code: 429", age_seconds=5)),
        ]
    )
    scheduler = _scheduler(session, {"archive_003": 5}, max_attempts=5)

    await scheduler._scan_once()

    assert session.retried == [("archive_001", "hash-archive_001")]


@pytest.mark.asyncio
async def test_sweep_stops_after_max_retries_per_sweep():
    old = _failed("Error code: 503 - unavailable", age_seconds=10_000)
    session = _FakeSession([_state(f"archive_00{i}", old) for i in range(1, 4)])
    scheduler = _scheduler(session, max_retries_per_sweep=2)

    await scheduler._scan_once()

    assert [archive_id for archive_id, _ in session.retried] == ["archive_001", "archive_002"]


@pytest.mark.asyncio
async def test_skipped_retry_does_not_use_the_sweep_budget():
    old = _failed("Error code: 503 - unavailable", age_seconds=10_000)
    session = _FakeSession(
        [_state("archive_001", old), _state("archive_002", old)],
        result={"status": "skipped", "reason": "session_busy"},
    )
    scheduler = _scheduler(session, max_retries_per_sweep=1)

    await scheduler._scan_once()

    assert len(session.retried) == 2


@pytest.mark.asyncio
async def test_sweep_limit_applies_to_each_user_separately():
    old = _failed("Error code: 503 - unavailable", age_seconds=10_000)
    sessions = {
        "s1": _FakeSession([_state("archive_001", old), _state("archive_002", old)]),
        "s2": _FakeSession([_state("archive_001", old)]),
        "s3": _FakeSession([_state("archive_001", old)]),
    }
    owners = {"s1": "user1", "s2": "user1", "s3": "user2"}

    async def open_session(session_id, ctx):
        return sessions[session_id]

    async def retry_archive(session_id, archive_id, ctx, *, expected_messages_sha256):
        assert ctx.user.user_id == owners[session_id]
        sessions[session_id].retried.append(archive_id)
        return {"status": "accepted"}

    async def paths(_agfs):
        for session_id, user_id in owners.items():
            yield f"/local/acct/user/{user_id}/sessions/{session_id}/.meta.json"

    scheduler = ArchiveRetryScheduler(
        SimpleNamespace(
            viking_fs=_FakeVikingFS({}), open=open_session, retry_archive=retry_archive
        ),
        ArchiveRetryConfig(enabled=True, max_retries_per_sweep=2),
        check_interval=1,
    )
    scheduler._iter_session_meta_paths = paths
    scheduler._get_agfs_client = lambda: None
    scheduler._pace_scan_read = _noop

    await scheduler._scan_once()

    assert sessions["s1"].retried == ["archive_001", "archive_002"]
    assert sessions["s2"].retried == []
    assert sessions["s3"].retried == ["archive_001"]
