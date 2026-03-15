"""
AgentMemory — persistent and in-session memory for autonomous agents.
"""

from __future__ import annotations

import time
from typing import Any, Optional
from pydantic import BaseModel, Field


class MemoryEntry(BaseModel):
    """A single memory record."""

    key: str
    value: Any
    timestamp: float = Field(default_factory=time.time)
    tags: list[str] = Field(default_factory=list)

    def matches(self, query: str) -> bool:
        """Return True if *query* appears in the key, stringified value, or tags."""
        q = query.lower()
        if q in self.key.lower():
            return True
        if q in str(self.value).lower():
            return True
        return any(q in tag.lower() for tag in self.tags)


class AgentMemory:
    """
    In-session key/value memory store with search and recency utilities.

    Usage
    -----
    >>> mem = AgentMemory()
    >>> mem.remember("user_name", "Alice")
    >>> mem.recall("user_name")
    'Alice'
    >>> mem.search("Alice")
    [MemoryEntry(key='user_name', value='Alice', ...)]
    """

    def __init__(self) -> None:
        self._store: dict[str, MemoryEntry] = {}
        self._insertion_order: list[str] = []

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def remember(self, key: str, value: Any, tags: Optional[list[str]] = None) -> None:
        """Store *value* under *key*, overwriting any previous entry.

        Parameters
        ----------
        key:
            Unique identifier for the memory.
        value:
            Anything serialisable (str, dict, list, …).
        tags:
            Optional list of string tags for grouping / search.
        """
        entry = MemoryEntry(key=key, value=value, tags=tags or [])
        if key in self._store:
            self._insertion_order.remove(key)
        self._store[key] = entry
        self._insertion_order.append(key)

    def recall(self, key: str) -> Optional[Any]:
        """Return the value stored under *key*, or ``None`` if absent.

        Parameters
        ----------
        key:
            The memory key to look up.
        """
        entry = self._store.get(key)
        return entry.value if entry else None

    def forget(self, key: str) -> bool:
        """Remove the entry for *key*.

        Returns
        -------
        bool
            ``True`` if the key existed and was removed, ``False`` otherwise.
        """
        if key in self._store:
            del self._store[key]
            self._insertion_order.remove(key)
            return True
        return False

    def get_recent(self, n: int = 10) -> list[MemoryEntry]:
        """Return the *n* most recently stored or updated entries.

        Parameters
        ----------
        n:
            Maximum number of entries to return.
        """
        recent_keys = self._insertion_order[-n:]
        return [self._store[k] for k in reversed(recent_keys)]

    def search(self, query: str) -> list[MemoryEntry]:
        """Return all entries whose key, value, or tags contain *query*.

        The search is case-insensitive substring matching.

        Parameters
        ----------
        query:
            Search term.
        """
        return [entry for entry in self._store.values() if entry.matches(query)]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def all_entries(self) -> list[MemoryEntry]:
        """Return all stored entries in insertion order."""
        return [self._store[k] for k in self._insertion_order]

    def clear(self) -> None:
        """Remove all stored memories."""
        self._store.clear()
        self._insertion_order.clear()

    def __len__(self) -> int:
        return len(self._store)

    def __repr__(self) -> str:
        return f"AgentMemory(entries={len(self._store)})"
