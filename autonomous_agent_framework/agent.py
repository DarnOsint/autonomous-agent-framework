"""
AutonomousAgent — top-level orchestrator for the autonomous agent framework.
"""

from __future__ import annotations

from typing import Any, Optional

from autonomous_agent_framework.evaluator import SelfEvaluator
from autonomous_agent_framework.loop import AgentLoop
from autonomous_agent_framework.memory import AgentMemory
from autonomous_agent_framework.planner import Planner, PlanStep
from autonomous_agent_framework.tools import ToolManager


class AutonomousAgent:
    """
    A fully autonomous agent that plans, acts, observes, and reflects in a
    continuous loop until its goal is achieved or a termination condition fires.

    Parameters
    ----------
    goal:
        The high-level objective the agent should accomplish.
    planner:
        A :class:`~autonomous_agent_framework.planner.Planner` instance.
    memory:
        A :class:`~autonomous_agent_framework.memory.AgentMemory` instance.
    tools:
        A :class:`~autonomous_agent_framework.tools.ToolManager` instance.
    evaluator:
        A :class:`~autonomous_agent_framework.evaluator.SelfEvaluator` instance.
    plan_steps:
        Optional list of step description strings to pre-populate the plan.
    max_iterations:
        Maximum number of loop iterations before forced termination.

    Usage
    -----
    >>> agent = AutonomousAgent(
    ...     goal="Summarise recent Python news",
    ...     planner=Planner(),
    ...     memory=AgentMemory(),
    ...     tools=ToolManager(),
    ...     evaluator=SelfEvaluator(),
    ... )
    >>> result = agent.run()
    """

    def __init__(
        self,
        goal: str,
        planner: Planner,
        memory: AgentMemory,
        tools: ToolManager,
        evaluator: SelfEvaluator,
        plan_steps: Optional[list[str]] = None,
        max_iterations: int = 50,
    ) -> None:
        self.goal = goal
        self.planner = planner
        self.memory = memory
        self.tools = tools
        self.evaluator = evaluator
        self.max_iterations = max_iterations

        self._plan_steps = plan_steps
        self._stopped: bool = False
        self._loop_iterations: int = 0
        self._failed_steps: int = 0
        self._last_output: Any = None

    # ------------------------------------------------------------------
    # Primary entry point
    # ------------------------------------------------------------------

    def run(self) -> dict:
        """Start the agent: create a plan, run the loop, return a summary.

        Returns
        -------
        dict
            A summary dict containing goal, iterations, last_output,
            termination_reason, and evaluation scores.
        """
        self._stopped = False
        self._loop_iterations = 0
        self._failed_steps = 0
        self._last_output = None

        # Persist the goal
        self.memory.remember("agent_goal", self.goal, tags=["meta"])

        # Create the initial plan
        self.plan()

        # Run the sense–plan–act–reflect loop
        loop = AgentLoop(max_iterations=self.max_iterations)
        summary = loop.run_loop(self)
        self._loop_iterations = loop.get_iterations()
        return summary

    # ------------------------------------------------------------------
    # Core agent cycle methods
    # ------------------------------------------------------------------

    def plan(self) -> None:
        """Generate (or regenerate) the plan for the current goal.

        Stores a snapshot of the plan in memory.
        """
        plan = self.planner.create_plan(self.goal, steps=self._plan_steps)
        self.memory.remember(
            "current_plan",
            [step.description for step in plan.steps],
            tags=["plan"],
        )

    def act(self) -> Any:
        """Execute the next action in the plan.

        Retrieves the next pending :class:`~autonomous_agent_framework.planner.PlanStep`,
        determines the best tool to call (by matching the step description to
        registered tool names), and invokes it.  Falls back to a no-op if no
        matching tool is found.

        Returns
        -------
        Any
            The raw result of the action (tool output or fallback message).

        Raises
        ------
        StopIteration
            When there are no more steps in the plan.
        """
        step: Optional[PlanStep] = self.planner.get_next_action()
        if step is None:
            raise StopIteration("No more steps in the plan.")

        self.memory.remember(
            f"step_{step.index}_description",
            step.description,
            tags=["step", "active"],
        )

        # Choose a tool: prefer exact name match, then substring match
        tool_name = self._resolve_tool(step.description)
        result: Any

        if tool_name:
            try:
                result = self.tools.call(tool_name, query=step.description)
                self.planner.mark_step_complete(result=str(result))
            except Exception as exc:
                result = f"Tool '{tool_name}' failed: {exc}"
                self.planner.mark_step_failed(reason=str(exc))
                self._failed_steps += 1
        else:
            # No matching tool — record an informational result
            result = f"[No tool matched] Step completed by reasoning: {step.description}"
            self.planner.mark_step_complete(result=result)

        self._last_output = result
        return result

    def observe(self, action_result: Any) -> None:
        """Store *action_result* in memory and score the action.

        Parameters
        ----------
        action_result:
            The output produced by :meth:`act`.
        """
        iteration_key = f"observation_{self._loop_iterations}"
        self.memory.remember(iteration_key, action_result, tags=["observation"])

        # Score the observation
        current_step = self.planner._get_in_progress()
        action_desc = current_step.description if current_step else "unknown action"
        eval_result = self.evaluator.score_action(action_desc, action_result)
        self.memory.remember(
            f"eval_{self._loop_iterations}",
            eval_result.model_dump(),
            tags=["evaluation"],
        )

    def reflect(self) -> None:
        """Evaluate progress and, if failing, request plan corrections.

        Calls :meth:`~autonomous_agent_framework.evaluator.SelfEvaluator.suggest_correction`
        and stores suggestions in memory for the next iteration.
        """
        progress = self.planner.evaluate_progress()
        self.memory.remember("latest_progress", progress, tags=["meta", "progress"])

        state_snapshot = {
            "goal": self.goal,
            "last_output": self._last_output,
            "iterations": self._loop_iterations,
            "failed_steps": self._failed_steps,
        }
        suggestions = self.evaluator.suggest_correction(state_snapshot)
        if suggestions:
            self.memory.remember(
                f"corrections_{self._loop_iterations}",
                suggestions,
                tags=["correction"],
            )

        # If too many failures, trigger a plan refinement
        if self._failed_steps > 2:
            self.planner.refine_plan(
                feedback="Multiple step failures — simplify remaining steps",
            )

    def stop(self) -> None:
        """Gracefully halt the agent on the next termination check."""
        self._stopped = True
        self.memory.remember("agent_stopped", True, tags=["meta"])

    # ------------------------------------------------------------------
    # Properties (read-only access for the loop and evaluator)
    # ------------------------------------------------------------------

    @property
    def stopped(self) -> bool:
        return self._stopped

    @property
    def last_output(self) -> Any:
        return self._last_output

    @property
    def loop_iterations(self) -> int:
        return self._loop_iterations

    @property
    def failed_steps(self) -> int:
        return self._failed_steps

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _resolve_tool(self, step_description: str) -> Optional[str]:
        """Return a registered tool name that best matches *step_description*."""
        available = self.tools.list_tools()
        if not available:
            return None
        desc_lower = step_description.lower()
        # Exact match
        for name in available:
            if name.lower() == desc_lower:
                return name
        # Substring match
        for name in available:
            if name.lower() in desc_lower or desc_lower in name.lower():
                return name
        # Default to the first tool as a catch-all
        return available[0] if available else None

    def __repr__(self) -> str:
        return (
            f"AutonomousAgent(goal={self.goal!r}, "
            f"stopped={self._stopped}, "
            f"iterations={self._loop_iterations})"
        )
