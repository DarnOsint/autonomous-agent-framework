"""
AgentLoop — run-loop orchestration with step handling and termination logic.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Optional
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from autonomous_agent_framework.agent import AutonomousAgent


class LoopConfig(BaseModel):
    """Configuration for the agent run-loop."""

    max_iterations: int = 50
    step_delay_seconds: float = 0.0
    stop_on_goal_achieved: bool = True
    stop_on_plan_complete: bool = True
    stop_on_consecutive_failures: int = 3


class LoopState(BaseModel):
    """Mutable state tracked across loop iterations."""

    iteration: int = 0
    consecutive_failures: int = 0
    goal_achieved: bool = False
    plan_complete: bool = False
    terminated: bool = False
    termination_reason: str = ""
    started_at: float = Field(default_factory=time.time)
    finished_at: Optional[float] = None


class AgentLoop:
    """
    Drives the sense–plan–act–reflect cycle for an :class:`AutonomousAgent`.

    Usage
    -----
    >>> from autonomous_agent_framework import AutonomousAgent, AgentLoop
    >>> loop = AgentLoop(max_iterations=10)
    >>> result = loop.run_loop(agent)
    """

    def __init__(
        self,
        max_iterations: int = 50,
        step_delay_seconds: float = 0.0,
        stop_on_goal_achieved: bool = True,
        stop_on_plan_complete: bool = True,
        stop_on_consecutive_failures: int = 3,
    ) -> None:
        self.config = LoopConfig(
            max_iterations=max_iterations,
            step_delay_seconds=step_delay_seconds,
            stop_on_goal_achieved=stop_on_goal_achieved,
            stop_on_plan_complete=stop_on_plan_complete,
            stop_on_consecutive_failures=stop_on_consecutive_failures,
        )
        self._state = LoopState()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run_loop(self, agent: "AutonomousAgent") -> dict:
        """Execute the full agent loop until a termination condition is met.

        The loop runs the following sequence each iteration:

        1. ``handle_step(agent)`` — act, observe, reflect
        2. ``check_termination(agent)`` — detect stop conditions

        Parameters
        ----------
        agent:
            The :class:`AutonomousAgent` instance to drive.

        Returns
        -------
        dict
            A summary containing the final state, iteration count, and
            termination reason.
        """
        self._state = LoopState()

        while not self._state.terminated:
            if self.config.step_delay_seconds > 0:
                time.sleep(self.config.step_delay_seconds)

            self._state.iteration += 1
            step_ok = self.handle_step(agent)

            if not step_ok:
                self._state.consecutive_failures += 1
            else:
                self._state.consecutive_failures = 0

            self.check_termination(agent)

        self._state.finished_at = time.time()
        return self._build_summary(agent)

    def handle_step(self, agent: "AutonomousAgent") -> bool:
        """Execute one plan step: act → observe → reflect.

        Parameters
        ----------
        agent:
            The running agent.

        Returns
        -------
        bool
            ``True`` if the step succeeded, ``False`` if it raised an error.
        """
        try:
            action_result = agent.act()
            agent.observe(action_result)
            agent.reflect()
            return True
        except StopIteration:
            # The agent signalled that the plan is exhausted
            self._state.plan_complete = True
            self._terminate("Plan exhausted (StopIteration)")
            return True
        except Exception as exc:
            # Record the failure but do not re-raise so the loop can continue
            agent.memory.remember(
                f"loop_error_iter_{self._state.iteration}",
                str(exc),
                tags=["error", "loop"],
            )
            return False

    def check_termination(self, agent: "AutonomousAgent") -> bool:
        """Evaluate all termination conditions and stop the loop if triggered.

        Parameters
        ----------
        agent:
            The running agent.

        Returns
        -------
        bool
            ``True`` if a termination condition was met (loop will stop).
        """
        cfg = self.config
        state = self._state

        # Max iterations
        if state.iteration >= cfg.max_iterations:
            self._terminate(f"Reached max_iterations ({cfg.max_iterations})")
            return True

        # Consecutive failures
        if state.consecutive_failures >= cfg.stop_on_consecutive_failures:
            self._terminate(
                f"Stopped after {state.consecutive_failures} consecutive failures"
            )
            return True

        # Goal achieved
        if cfg.stop_on_goal_achieved and not state.goal_achieved:
            agent_state = self._snapshot(agent)
            if agent.evaluator.check_goal_achieved(agent_state, agent.goal):
                state.goal_achieved = True
                self._terminate("Goal achieved")
                return True

        # Plan complete
        if cfg.stop_on_plan_complete:
            progress = agent.planner.evaluate_progress()
            if progress.get("is_complete"):
                state.plan_complete = True
                self._terminate("Plan complete")
                return True

        # Agent stopped itself
        if agent.stopped:
            self._terminate("Agent called stop()")
            return True

        return False

    def get_iterations(self) -> int:
        """Return the total number of loop iterations executed so far."""
        return self._state.iteration

    @property
    def state(self) -> LoopState:
        """Read-only access to the current loop state."""
        return self._state

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _terminate(self, reason: str) -> None:
        self._state.terminated = True
        self._state.termination_reason = reason

    @staticmethod
    def _snapshot(agent: "AutonomousAgent") -> dict:
        """Build a lightweight state snapshot for evaluation."""
        return {
            "goal": agent.goal,
            "last_output": agent.last_output,
            "iterations": agent.loop_iterations,
            "failed_steps": agent.failed_steps,
        }

    def _build_summary(self, agent: "AutonomousAgent") -> dict:
        elapsed = (
            (self._state.finished_at or time.time()) - self._state.started_at
        )
        return {
            "goal": agent.goal,
            "iterations": self._state.iteration,
            "goal_achieved": self._state.goal_achieved,
            "plan_complete": self._state.plan_complete,
            "termination_reason": self._state.termination_reason,
            "elapsed_seconds": round(elapsed, 3),
            "last_output": agent.last_output,
            "average_eval_score": agent.evaluator.average_score(),
        }

    def __repr__(self) -> str:
        return (
            f"AgentLoop(max_iterations={self.config.max_iterations}, "
            f"iteration={self._state.iteration}, "
            f"terminated={self._state.terminated})"
        )
