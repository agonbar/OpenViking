# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Background sweep that re-enqueues archives whose memory extraction failed transiently."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict

from openviking.observability.log_safety import short_hash
from openviking.server.identity import RequestContext, Role
from openviking.service.session.auto_commit import (
    SessionAutoCommitScheduler,
    _account_id_from_meta_path,
    _session_id_from_meta_path,
    _user_id_from_meta_path,
)
from openviking.utils.time_utils import parse_iso_datetime
from openviking_cli.session.user_id import UserIdentifier
from openviking_cli.utils import get_logger

logger = get_logger(__name__)

# ``Session.retry_archive`` keeps the previous marker as ``.failure-before-<task_id>.json``
# on every retry, so counting those files gives a durable per-archive attempt count.
_ATTEMPT_MARKER_PREFIX = ".failure-before-"

# The provider error text stored in ``.failed.json``: HTTP 429 and 5xx or a timeout.
_TRANSIENT_FAILURE_RE = re.compile(
    r"\berror\s+code:\s*(?:429|5\d\d)\b|\btime(?:d\s+)?out", re.IGNORECASE
)


def is_transient_failure(failed: Dict[str, Any]) -> bool:
    """True when ``.failed.json`` records a memory extraction cut short by a transient model error."""
    return failed.get("stage") == "memory_extraction" and bool(
        _TRANSIENT_FAILURE_RE.search(str(failed.get("error") or ""))
    )


def is_retry_due(
    failed: Dict[str, Any], attempts: int, now: datetime, initial_backoff: float
) -> bool:
    """True once ``initial_backoff * 2**attempts`` seconds have passed since the failure."""
    try:
        failed_at = parse_iso_datetime(str(failed.get("failed_at") or ""))
    except ValueError:
        return True
    if failed_at.tzinfo is None:
        failed_at = failed_at.replace(tzinfo=timezone.utc)
    return now >= failed_at + timedelta(seconds=initial_backoff * 2**attempts)


class ArchiveRetryScheduler(SessionAutoCommitScheduler):
    """Periodically retry failed archives through ``SessionService.retry_archive``.

    Reuses the auto-commit scheduler's loop and session listing. The retry itself,
    with its busy, ownership and hash checks, stays in ``Session.retry_archive``.
    """

    async def _scan_once(self) -> None:
        self._scan_failures = 0
        now = datetime.now(timezone.utc)
        limit = self._config.max_retries_per_sweep
        accepted: Dict[tuple[str, str], int] = {}
        agfs = self._get_agfs_client()
        async for meta_path in self._iter_session_meta_paths(agfs):
            session_id = _session_id_from_meta_path(meta_path)
            account_id = _account_id_from_meta_path(meta_path)
            user_id = _user_id_from_meta_path(meta_path)
            if not session_id or not account_id or not user_id:
                continue
            user = (account_id, user_id)
            if accepted.get(user, 0) >= limit:
                continue
            await self._pace_scan_read()
            ctx = RequestContext(
                user=UserIdentifier(account_id=account_id, user_id=user_id),
                role=Role.USER,
            )
            try:
                accepted[user] = accepted.get(user, 0) + await self._retry_session(
                    session_id, ctx, now, limit - accepted.get(user, 0)
                )
            except Exception as exc:
                self._scan_failures += 1
                logger.info(
                    "archive retry skipped session session_hash=%s error_type=%s",
                    short_hash(session_id),
                    type(exc).__name__,
                    extra={"degraded": True, "error_type": type(exc).__name__},
                )
        if any(accepted.values()):
            logger.info("archive retry sweep completed accepted=%d", sum(accepted.values()))

    async def _retry_session(
        self, session_id: str, ctx: RequestContext, now: datetime, limit: int
    ) -> int:
        session = await self._session_service.open(session_id, ctx)
        accepted = 0
        for state in await session.list_failed_archives():
            if accepted >= limit:
                break
            if not is_transient_failure(state.failed):
                continue
            entries = await self._session_service.viking_fs.ls(
                state.archive_uri, show_all_hidden=True, ctx=ctx
            )
            attempts = sum(
                1
                for entry in entries
                if str(entry.get("name") if isinstance(entry, dict) else entry).startswith(
                    _ATTEMPT_MARKER_PREFIX
                )
            )
            if attempts >= self._config.max_attempts or not is_retry_due(
                state.failed, attempts, now, self._config.initial_backoff_seconds
            ):
                continue
            result = await self._session_service.retry_archive(
                session_id,
                state.archive_id,
                ctx,
                expected_messages_sha256=await session.archive_messages_sha256(state.archive_id),
            )
            if result.get("status") == "accepted":
                accepted += 1
                logger.info(
                    "archive retry accepted session_hash=%s archive_id=%s attempt=%d",
                    short_hash(session_id),
                    state.archive_id,
                    attempts + 1,
                )
        return accepted
