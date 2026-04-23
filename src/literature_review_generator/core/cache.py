"""
Cache manager implementations for the Literature Review Generator.
"""

from __future__ import annotations

import logging
import pickle
import time
from collections import OrderedDict
from typing import Any, Optional

try:
    import redis
except Exception:  # pragma: no cover - optional dependency
    redis = None

from .config import get_config
from .interfaces import CacheError, ICacheManager


logger = logging.getLogger(__name__)


def _parse_memory_limit(value: str) -> int:
    """Parse a human-readable memory limit string into bytes."""
    value = value.strip().lower()
    units = {
        "b": 1,
        "kb": 1024,
        "mb": 1024 ** 2,
        "gb": 1024 ** 3,
    }

    for unit, multiplier in units.items():
        if value.endswith(unit):
            number = value[: -len(unit)].strip()
            return int(float(number) * multiplier)

    return int(float(value))


class InMemoryCacheManager(ICacheManager):
    """TTL-aware in-memory cache with approximate memory-based eviction."""

    def __init__(self, ttl_seconds: Optional[int] = None, max_memory: Optional[str] = None):
        self.config = get_config()
        self.default_ttl = ttl_seconds or self.config.cache.ttl_seconds
        self.max_bytes = _parse_memory_limit(max_memory or self.config.cache.max_memory)
        self._entries: OrderedDict[str, tuple[Optional[float], Any, int]] = OrderedDict()
        self._total_bytes = 0

    def get(self, key: str) -> Optional[Any]:
        self._prune_expired()
        entry = self._entries.get(key)
        if entry is None:
            return None

        expires_at, value, size = entry
        if expires_at is not None and expires_at <= time.time():
            self._delete_internal(key)
            return None

        self._entries.move_to_end(key)
        return value

    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        self._prune_expired()
        serialized = pickle.dumps(value)
        size = len(serialized)
        expires_at = None if ttl == 0 else time.time() + (ttl or self.default_ttl)

        if key in self._entries:
            self._delete_internal(key)

        self._entries[key] = (expires_at, value, size)
        self._total_bytes += size
        self._enforce_memory_limit()

    def delete(self, key: str) -> None:
        self._delete_internal(key)

    def clear(self) -> None:
        self._entries.clear()
        self._total_bytes = 0

    def _delete_internal(self, key: str) -> None:
        entry = self._entries.pop(key, None)
        if entry is not None:
            self._total_bytes -= entry[2]

    def _prune_expired(self) -> None:
        now = time.time()
        expired_keys = [
            key
            for key, (expires_at, _, _) in self._entries.items()
            if expires_at is not None and expires_at <= now
        ]
        for key in expired_keys:
            self._delete_internal(key)

    def _enforce_memory_limit(self) -> None:
        while self._total_bytes > self.max_bytes and self._entries:
            oldest_key, _ = self._entries.popitem(last=False)
            logger.debug("Evicted cache entry %s to honor memory limit", oldest_key)
            # _delete_internal can't be used after popitem
            # because the entry is already gone.
            # Recompute directly from popped value.
            # This branch remains simple and deterministic.
            self._recalculate_size()

    def _recalculate_size(self) -> None:
        self._total_bytes = sum(entry[2] for entry in self._entries.values())

    def get_stats(self) -> dict[str, int]:
        """Expose simple cache statistics for debugging."""
        self._prune_expired()
        return {
            "entries": len(self._entries),
            "total_bytes": self._total_bytes,
            "max_bytes": self.max_bytes,
        }


class RedisCacheManager(ICacheManager):
    """Redis-backed cache manager using a connection pool."""

    def __init__(self, redis_url: Optional[str] = None, ttl_seconds: Optional[int] = None):
        if redis is None:
            raise CacheError("redis package is not available")

        self.config = get_config()
        self.default_ttl = ttl_seconds or self.config.cache.ttl_seconds
        url = redis_url or self.config.cache.redis_url

        try:
            self.pool = redis.ConnectionPool.from_url(url, decode_responses=False)
            self.client = redis.Redis(connection_pool=self.pool)
            self.client.ping()
        except Exception as exc:
            raise CacheError(f"Failed to initialize Redis cache: {exc}") from exc

    def get(self, key: str) -> Optional[Any]:
        try:
            payload = self.client.get(key)
            if payload is None:
                return None
            return pickle.loads(payload)
        except Exception as exc:
            raise CacheError(f"Redis get failed for key {key}: {exc}") from exc

    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        try:
            payload = pickle.dumps(value)
            effective_ttl = ttl or self.default_ttl
            if effective_ttl <= 0:
                self.client.set(key, payload)
            else:
                self.client.setex(key, effective_ttl, payload)
        except Exception as exc:
            raise CacheError(f"Redis set failed for key {key}: {exc}") from exc

    def delete(self, key: str) -> None:
        try:
            self.client.delete(key)
        except Exception as exc:
            raise CacheError(f"Redis delete failed for key {key}: {exc}") from exc

    def clear(self) -> None:
        try:
            self.client.flushdb()
        except Exception as exc:
            raise CacheError(f"Redis clear failed: {exc}") from exc


def create_cache_manager() -> ICacheManager:
    """Create the best available cache manager for the current environment."""
    config = get_config()
    if not config.cache.enabled:
        return InMemoryCacheManager(ttl_seconds=0, max_memory=config.cache.max_memory)

    if redis is not None:
        try:
            cache = RedisCacheManager()
            logger.info("Using Redis-backed cache manager")
            return cache
        except Exception as exc:
            logger.warning("Falling back to in-memory cache because Redis is unavailable: %s", exc)

    logger.info("Using in-memory cache manager")
    return InMemoryCacheManager()
