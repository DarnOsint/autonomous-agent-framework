"""
ToolManager — dynamic tool registration, execution, and usage logging.
"""

from __future__ import annotations

import inspect
import time
from typing import Any, Callable, Optional
from pydantic import BaseModel, Field


class ToolSchema(BaseModel):
    """JSON-schema-like description of a registered tool."""

    name: str
    description: str
    parameters: dict[str, Any] = Field(default_factory=dict)


class ToolUsageRecord(BaseModel):
    """A log entry for a single tool invocation."""

    tool_name: str
    kwargs: dict[str, Any]
    result: Any
    error: Optional[str] = None
    timestamp: float = Field(default_factory=time.time)
    duration_ms: float = 0.0


class ToolManager:
    """
    Registry and executor for agent tools.

    Tools are plain Python callables. Register them with :meth:`register`
    and invoke them by name with :meth:`call`.

    Usage
    -----
    >>> tm = ToolManager()
    >>> def add(a: int, b: int) -> int:
    ...     return a + b
    >>> tm.register("add", add, description="Add two integers")
    >>> tm.call("add", a=3, b=4)
    7
    """

    def __init__(self) -> None:
        self._tools: dict[str, Callable] = {}
        self._schemas: dict[str, ToolSchema] = {}
        self._usage_log: list[ToolUsageRecord] = []

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(
        self,
        name: str,
        fn: Callable,
        description: str = "",
        schema: Optional[dict[str, Any]] = None,
    ) -> None:
        """Register a callable as a named tool.

        Parameters
        ----------
        name:
            Unique tool identifier.
        fn:
            The Python callable to invoke.
        description:
            Human-readable description of what the tool does.
        schema:
            Optional parameter schema (dict). Auto-derived from type
            hints when omitted.
        """
        if not callable(fn):
            raise TypeError(f"Tool '{name}' must be callable, got {type(fn)}")
        self._tools[name] = fn
        self._schemas[name] = ToolSchema(
            name=name,
            description=description or (fn.__doc__ or "").strip().split("\n")[0],
            parameters=schema or self._infer_schema(fn),
        )

    def unregister(self, name: str) -> bool:
        """Remove a tool by name. Returns ``True`` if it existed."""
        if name in self._tools:
            del self._tools[name]
            del self._schemas[name]
            return True
        return False

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def call(self, name: str, **kwargs: Any) -> Any:
        """Invoke the tool named *name* with the given keyword arguments.

        All calls are recorded in the usage log via :meth:`log_usage`.

        Parameters
        ----------
        name:
            The registered tool name.
        **kwargs:
            Arguments forwarded to the tool callable.

        Raises
        ------
        KeyError
            If *name* is not a registered tool.
        """
        if name not in self._tools:
            available = ", ".join(self._tools) or "(none)"
            raise KeyError(
                f"Tool '{name}' is not registered. Available tools: {available}"
            )
        fn = self._tools[name]
        start = time.perf_counter()
        error: Optional[str] = None
        result: Any = None
        try:
            result = fn(**kwargs)
        except Exception as exc:
            error = str(exc)
            raise
        finally:
            duration_ms = (time.perf_counter() - start) * 1000
            self.log_usage(name, result=result, kwargs=kwargs, error=error, duration_ms=duration_ms)
        return result

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def list_tools(self) -> list[str]:
        """Return a sorted list of registered tool names."""
        return sorted(self._tools.keys())

    def get_schema(self, name: str) -> ToolSchema:
        """Return the :class:`ToolSchema` for the named tool.

        Raises
        ------
        KeyError
            If *name* is not registered.
        """
        if name not in self._schemas:
            raise KeyError(f"No tool named '{name}'.")
        return self._schemas[name]

    def all_schemas(self) -> list[ToolSchema]:
        """Return schemas for all registered tools, sorted by name."""
        return [self._schemas[n] for n in sorted(self._schemas)]

    # ------------------------------------------------------------------
    # Usage log
    # ------------------------------------------------------------------

    def log_usage(
        self,
        name: str,
        result: Any,
        kwargs: Optional[dict[str, Any]] = None,
        error: Optional[str] = None,
        duration_ms: float = 0.0,
    ) -> ToolUsageRecord:
        """Append a usage record for *name* to the internal log.

        Parameters
        ----------
        name:
            Tool name that was (or would be) invoked.
        result:
            The value returned by the tool.
        kwargs:
            Arguments that were passed to the tool.
        error:
            Error message if the call raised an exception.
        duration_ms:
            Wall-clock execution time in milliseconds.
        """
        record = ToolUsageRecord(
            tool_name=name,
            kwargs=kwargs or {},
            result=result,
            error=error,
            duration_ms=duration_ms,
        )
        self._usage_log.append(record)
        return record

    def get_usage_log(self) -> list[ToolUsageRecord]:
        """Return a copy of the full usage log."""
        return list(self._usage_log)

    def usage_summary(self) -> dict[str, int]:
        """Return a dict mapping tool name → call count."""
        summary: dict[str, int] = {}
        for record in self._usage_log:
            summary[record.tool_name] = summary.get(record.tool_name, 0) + 1
        return summary

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _infer_schema(fn: Callable) -> dict[str, Any]:
        """Build a minimal parameter schema from the callable's type hints."""
        sig = inspect.signature(fn)
        hints = fn.__annotations__ if hasattr(fn, "__annotations__") else {}
        params: dict[str, Any] = {}
        for param_name, param in sig.parameters.items():
            if param_name in ("self", "cls"):
                continue
            info: dict[str, Any] = {}
            if param_name in hints:
                hint = hints[param_name]
                info["type"] = getattr(hint, "__name__", str(hint))
            if param.default is not inspect.Parameter.empty:
                info["default"] = param.default
            else:
                info["required"] = True
            params[param_name] = info
        return params

    def __repr__(self) -> str:
        return f"ToolManager(tools={self.list_tools()})"
