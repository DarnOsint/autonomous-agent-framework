"""
Autonomous Agent Framework
~~~~~~~~~~~~~~~~~~~~~~~~~~

A framework for building fully autonomous AI agents with planning,
memory, tools, and self-evaluation capabilities.
"""

from autonomous_agent_framework.agent import AutonomousAgent
from autonomous_agent_framework.planner import Planner
from autonomous_agent_framework.memory import AgentMemory
from autonomous_agent_framework.tools import ToolManager
from autonomous_agent_framework.evaluator import SelfEvaluator
from autonomous_agent_framework.loop import AgentLoop

__all__ = [
    "AutonomousAgent",
    "Planner",
    "AgentMemory",
    "ToolManager",
    "SelfEvaluator",
    "AgentLoop",
]

__version__ = "0.1.0"
__author__ = "DarnOsint"
__license__ = "MIT"
