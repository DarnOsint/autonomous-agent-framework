"""
SelfEvaluator — goal-checking, action scoring, and correction suggestions.
"""

from __future__ import annotations

import re
import time
from typing import Any, Optional
from pydantic import BaseModel, Field


class EvaluationResult(BaseModel):
    """The result of evaluating an output or action."""

    score: float  # 0.0 – 1.0
    passed: bool
    reasoning: str
    suggestions: list[str] = Field(default_factory=list)
    timestamp: float = Field(default_factory=time.time)


class SelfEvaluator:
    """
    Heuristic self-evaluation engine for autonomous agents.

    Scores are in the range ``[0.0, 1.0]``.  Override the private
    ``_score_*`` helpers to plug in an LLM-based evaluator.

    Usage
    -----
    >>> ev = SelfEvaluator(pass_threshold=0.6)
    >>> ev.evaluate_output("The capital of France is Paris.", goal="Find France's capital")
    EvaluationResult(score=0.85, passed=True, ...)
    """

    def __init__(self, pass_threshold: float = 0.6) -> None:
        if not (0.0 <= pass_threshold <= 1.0):
            raise ValueError("pass_threshold must be between 0.0 and 1.0")
        self.pass_threshold = pass_threshold
        self._history: list[EvaluationResult] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate_output(self, output: Any, goal: str) -> EvaluationResult:
        """Score *output* against *goal* and return an :class:`EvaluationResult`.

        Parameters
        ----------
        output:
            The agent's produced output (string, dict, list, …).
        goal:
            The high-level objective the output should satisfy.
        """
        output_str = str(output)
        score = self._score_output(output_str, goal)
        passed = score >= self.pass_threshold
        reasoning = self._build_reasoning(output_str, goal, score)
        suggestions = [] if passed else self._build_suggestions(output_str, goal)

        result = EvaluationResult(
            score=round(score, 3),
            passed=passed,
            reasoning=reasoning,
            suggestions=suggestions,
        )
        self._history.append(result)
        return result

    def check_goal_achieved(self, state: dict[str, Any], goal: str) -> bool:
        """Return ``True`` when the current agent state satisfies *goal*.

        Parameters
        ----------
        state:
            A snapshot of the agent's current state (memory, last output, …).
        goal:
            The high-level goal string.
        """
        # Extract the most informative value from state to evaluate
        output = state.get("last_output") or state.get("output") or str(state)
        result = self.evaluate_output(output, goal)
        return result.passed

    def score_action(self, action: str, result: Any) -> EvaluationResult:
        """Score how effective a single *action* was given its *result*.

        Parameters
        ----------
        action:
            A description of the action that was taken.
        result:
            The outcome produced by the action.
        """
        result_str = str(result)
        score = self._score_action(action, result_str)
        passed = score >= self.pass_threshold
        reasoning = (
            f"Action '{action}' produced a result of length {len(result_str)} chars. "
            f"Effectiveness score: {score:.2f}."
        )
        suggestions = (
            [f"Consider revising the approach for: '{action}'"] if not passed else []
        )

        ev = EvaluationResult(
            score=round(score, 3),
            passed=passed,
            reasoning=reasoning,
            suggestions=suggestions,
        )
        self._history.append(ev)
        return ev

    def suggest_correction(self, state: dict[str, Any]) -> list[str]:
        """Return a list of corrective suggestions based on *state*.

        Parameters
        ----------
        state:
            A snapshot of the agent's current state.
        """
        suggestions: list[str] = []
        last_output = str(state.get("last_output", ""))
        goal = str(state.get("goal", ""))
        iterations = state.get("iterations", 0)

        if not last_output or last_output.lower() in ("none", "null", ""):
            suggestions.append("The last action produced no output — try a different tool or approach.")

        if goal and len(last_output) < 20:
            suggestions.append(
                f"Output is very short for goal '{goal}'. Consider gathering more information."
            )

        if iterations and int(iterations) > 10:
            suggestions.append(
                "Many iterations without completion — consider simplifying the remaining steps."
            )

        failed_steps = state.get("failed_steps", 0)
        if failed_steps and int(failed_steps) > 2:
            suggestions.append(
                "Multiple step failures detected. Re-evaluate the plan or decompose steps further."
            )

        if not suggestions:
            suggestions.append("No specific corrections identified. Continue with the current plan.")

        return suggestions

    # ------------------------------------------------------------------
    # History / analytics
    # ------------------------------------------------------------------

    def average_score(self) -> float:
        """Return the mean evaluation score across all recorded evaluations."""
        if not self._history:
            return 0.0
        return round(sum(e.score for e in self._history) / len(self._history), 3)

    def get_history(self) -> list[EvaluationResult]:
        """Return a copy of all evaluation results."""
        return list(self._history)

    # ------------------------------------------------------------------
    # Scoring internals (override for LLM-backed evaluation)
    # ------------------------------------------------------------------

    def _score_output(self, output: str, goal: str) -> float:
        """Heuristic score for *output* relative to *goal* (0 – 1)."""
        if not output or output.lower() in ("none", "null", ""):
            return 0.0

        score = 0.0

        # Keyword overlap between goal and output
        goal_words = set(re.findall(r"\w+", goal.lower()))
        output_words = set(re.findall(r"\w+", output.lower()))
        stop_words = {"the", "a", "an", "is", "in", "of", "to", "and", "or", "for"}
        goal_words -= stop_words
        if goal_words:
            overlap = len(goal_words & output_words) / len(goal_words)
            score += overlap * 0.5

        # Length heuristic: more content is generally better (up to ~500 chars)
        length_score = min(len(output) / 500, 1.0)
        score += length_score * 0.3

        # Structure bonus (contains sentences or lists)
        if re.search(r"[.!?]", output):
            score += 0.1
        if re.search(r"(\n[-*]|\d+\.)", output):
            score += 0.1

        return min(score, 1.0)

    def _score_action(self, action: str, result: str) -> float:
        """Heuristic score for an action/result pair (0 – 1)."""
        if not result or result.lower() in ("none", "null", "error", ""):
            return 0.05

        base = 0.5
        # Penalise very short results
        if len(result) < 10:
            base -= 0.2
        elif len(result) > 100:
            base += 0.2

        # Error signals in result
        if re.search(r"\berror\b|\bfailed\b|\bexception\b", result, re.I):
            base -= 0.3

        return max(0.0, min(base, 1.0))

    @staticmethod
    def _build_reasoning(output: str, goal: str, score: float) -> str:
        return (
            f"Evaluated output ({len(output)} chars) against goal '{goal}'. "
            f"Computed score: {score:.2f}."
        )

    @staticmethod
    def _build_suggestions(output: str, goal: str) -> list[str]:
        return [
            f"Output did not sufficiently address the goal: '{goal}'.",
            "Try providing more detail, using different tools, or re-planning.",
        ]

    def __repr__(self) -> str:
        return (
            f"SelfEvaluator(threshold={self.pass_threshold}, "
            f"evaluations={len(self._history)})"
        )
