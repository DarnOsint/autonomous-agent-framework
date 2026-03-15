"""
Planner — multi-step plan creation, refinement, and progress tracking.
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class StepStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class PlanStep(BaseModel):
    """A single step inside a plan."""

    index: int
    description: str
    status: StepStatus = StepStatus.PENDING
    result: Optional[str] = None
    created_at: float = Field(default_factory=time.time)
    completed_at: Optional[float] = None

    def complete(self, result: Optional[str] = None) -> None:
        self.status = StepStatus.COMPLETED
        self.result = result
        self.completed_at = time.time()

    def fail(self, reason: Optional[str] = None) -> None:
        self.status = StepStatus.FAILED
        self.result = reason
        self.completed_at = time.time()

    def skip(self) -> None:
        self.status = StepStatus.SKIPPED
        self.completed_at = time.time()


class Plan(BaseModel):
    """An ordered collection of steps toward a goal."""

    goal: str
    steps: list[PlanStep] = Field(default_factory=list)
    created_at: float = Field(default_factory=time.time)

    @property
    def current_index(self) -> int:
        for step in self.steps:
            if step.status in (StepStatus.PENDING, StepStatus.IN_PROGRESS):
                return step.index
        return len(self.steps)

    @property
    def progress_ratio(self) -> float:
        if not self.steps:
            return 0.0
        done = sum(
            1
            for s in self.steps
            if s.status in (StepStatus.COMPLETED, StepStatus.SKIPPED)
        )
        return done / len(self.steps)

    @property
    def is_complete(self) -> bool:
        return self.progress_ratio == 1.0


class Planner:
    """
    Creates and manages multi-step plans for an autonomous agent.

    Usage
    -----
    >>> planner = Planner()
    >>> planner.create_plan("Write a blog post about async Python", steps=[
    ...     "Research async patterns",
    ...     "Draft outline",
    ...     "Write draft",
    ...     "Proofread and finalize",
    ... ])
    >>> planner.get_next_action()
    PlanStep(index=0, description='Research async patterns', ...)
    """

    def __init__(self, max_steps: int = 20) -> None:
        self._plan: Optional[Plan] = None
        self._history: list[Plan] = []
        self.max_steps = max_steps

    # ------------------------------------------------------------------
    # Plan lifecycle
    # ------------------------------------------------------------------

    def create_plan(
        self, goal: str, steps: Optional[list[str]] = None
    ) -> Plan:
        """Create a new plan for *goal*.

        Parameters
        ----------
        goal:
            The high-level objective the agent should achieve.
        steps:
            Optional list of step descriptions. If omitted a single
            placeholder step is created so the agent can self-populate.
        """
        if self._plan is not None:
            self._history.append(self._plan)

        step_descriptions = steps or [f"Accomplish: {goal}"]
        plan_steps = [
            PlanStep(index=i, description=desc)
            for i, desc in enumerate(step_descriptions[: self.max_steps])
        ]
        self._plan = Plan(goal=goal, steps=plan_steps)
        return self._plan

    def refine_plan(self, feedback: str, additional_steps: Optional[list[str]] = None) -> Plan:
        """Adjust the current plan based on *feedback*.

        New steps can be appended and the feedback is stored as a note
        on the first pending step's description.

        Parameters
        ----------
        feedback:
            Human-readable explanation of what needs to change.
        additional_steps:
            Extra step descriptions to append after the last pending step.
        """
        if self._plan is None:
            raise RuntimeError("No active plan to refine. Call create_plan() first.")

        # Annotate the next pending step with the feedback
        next_step = self._get_next_pending()
        if next_step is not None:
            next_step.description = f"[Refined: {feedback}] {next_step.description}"

        # Append any extra steps
        if additional_steps:
            current_max = len(self._plan.steps)
            for i, desc in enumerate(additional_steps):
                idx = current_max + i
                if idx >= self.max_steps:
                    break
                self._plan.steps.append(PlanStep(index=idx, description=desc))

        return self._plan

    def get_next_action(self) -> Optional[PlanStep]:
        """Return the next pending step, or ``None`` if the plan is complete.

        The returned step's status is updated to ``IN_PROGRESS``.
        """
        step = self._get_next_pending()
        if step is not None:
            step.status = StepStatus.IN_PROGRESS
        return step

    def evaluate_progress(self) -> dict:
        """Return a snapshot of the current plan's progress.

        Returns
        -------
        dict
            Keys: ``goal``, ``total_steps``, ``completed``, ``failed``,
            ``pending``, ``progress_pct``, ``is_complete``.
        """
        if self._plan is None:
            return {"error": "No active plan."}

        status_counts: dict[str, int] = {s.value: 0 for s in StepStatus}
        for step in self._plan.steps:
            status_counts[step.status.value] += 1

        return {
            "goal": self._plan.goal,
            "total_steps": len(self._plan.steps),
            "completed": status_counts[StepStatus.COMPLETED.value],
            "failed": status_counts[StepStatus.FAILED.value],
            "skipped": status_counts[StepStatus.SKIPPED.value],
            "pending": status_counts[StepStatus.PENDING.value],
            "in_progress": status_counts[StepStatus.IN_PROGRESS.value],
            "progress_pct": round(self._plan.progress_ratio * 100, 1),
            "is_complete": self._plan.is_complete,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def mark_step_complete(self, result: Optional[str] = None) -> None:
        """Mark the currently in-progress step as completed."""
        step = self._get_in_progress()
        if step:
            step.complete(result)

    def mark_step_failed(self, reason: Optional[str] = None) -> None:
        """Mark the currently in-progress step as failed."""
        step = self._get_in_progress()
        if step:
            step.fail(reason)

    @property
    def current_plan(self) -> Optional[Plan]:
        return self._plan

    def _get_next_pending(self) -> Optional[PlanStep]:
        if self._plan is None:
            return None
        for step in self._plan.steps:
            if step.status == StepStatus.PENDING:
                return step
        return None

    def _get_in_progress(self) -> Optional[PlanStep]:
        if self._plan is None:
            return None
        for step in self._plan.steps:
            if step.status == StepStatus.IN_PROGRESS:
                return step
        return None

    def __repr__(self) -> str:
        if self._plan:
            return (
                f"Planner(goal={self._plan.goal!r}, "
                f"progress={self._plan.progress_ratio:.0%})"
            )
        return "Planner(no active plan)"
