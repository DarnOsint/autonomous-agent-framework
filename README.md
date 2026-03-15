## 💖 Support This Project — Donations Keep It Free!
Built for the developer and AI agent community. If this saved you hours of work, please consider donating:
- **Bitcoin (BTC):** `bc1pzwa89e05x3ym25729tdduc0t77ktpe2xf24mwlw6ryamx3dz6v9q478eul`
- **Solana (SOL):** `DScse4Skd1JpW3sc7RrdMeJdZVkUpXw6X98B28Uv9Gmp`

Every contribution keeps this project free and actively maintained. Thank you! 🙏

---

# Autonomous Agent Framework

A Python framework for building fully autonomous AI agents with planning, memory, tools, and self-evaluation capabilities.

## Features

- **Planning** — Multi-step plan creation, refinement, and progress tracking
- **Memory** — Persistent and in-session memory with search and recall
- **Tools** — Dynamic tool registration, execution, schema introspection, and usage logging
- **Self-Evaluation** — Goal-checking, action scoring, and correction suggestions
- **Agent Loop** — Robust run loop with step handling, termination checking, and iteration tracking

## Project Structure

```
autonomous-agent-framework/
├── autonomous_agent_framework/
│   ├── __init__.py
│   ├── agent.py        # AutonomousAgent
│   ├── planner.py      # Planner
│   ├── memory.py       # AgentMemory
│   ├── tools.py        # ToolManager
│   ├── evaluator.py    # SelfEvaluator
│   └── loop.py         # AgentLoop
├── examples/
│   ├── build_autonomous_agent.py
│   └── multi_step_task.py
├── requirements.txt
├── LICENSE
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from autonomous_agent_framework import AutonomousAgent, Planner, AgentMemory, ToolManager, SelfEvaluator, AgentLoop

# Set up components
memory = AgentMemory()
planner = Planner()
tools = ToolManager()
evaluator = SelfEvaluator()

# Register a tool
def fetch_data(query: str) -> str:
    return f"Results for: {query}"

tools.register("fetch_data", fetch_data, description="Fetch data for a query")

# Create and run the agent
agent = AutonomousAgent(
    goal="Research and summarize Python async patterns",
    planner=planner,
    memory=memory,
    tools=tools,
    evaluator=evaluator,
)

result = agent.run()
print(result)
```

## Core Components

### AutonomousAgent

The top-level agent orchestrator.

| Method | Description |
|---|---|
| `run()` | Start the agent and return the final result |
| `plan()` | Generate a plan for the current goal |
| `act()` | Execute the next planned action |
| `observe()` | Process and store the result of an action |
| `reflect()` | Evaluate progress and adjust the plan |
| `stop()` | Halt the agent gracefully |

### Planner

| Method | Description |
|---|---|
| `create_plan(goal)` | Create a new multi-step plan |
| `refine_plan(feedback)` | Adjust the plan based on feedback |
| `get_next_action()` | Return the next action to execute |
| `evaluate_progress()` | Assess how far along the plan is |

### AgentMemory

| Method | Description |
|---|---|
| `remember(key, value)` | Store a memory entry |
| `recall(key)` | Retrieve a specific memory entry |
| `forget(key)` | Remove a memory entry |
| `get_recent(n)` | Get the n most recent entries |
| `search(query)` | Full-text search across memories |

### ToolManager

| Method | Description |
|---|---|
| `register(name, fn, description, schema)` | Register a callable tool |
| `call(name, **kwargs)` | Invoke a registered tool |
| `list_tools()` | List all registered tool names |
| `get_schema(name)` | Return the schema for a tool |
| `log_usage(name, result)` | Log a tool call and its result |

### SelfEvaluator

| Method | Description |
|---|---|
| `evaluate_output(output, goal)` | Score the quality of an output |
| `check_goal_achieved(state, goal)` | Determine if the goal is complete |
| `score_action(action, result)` | Score a single action's effectiveness |
| `suggest_correction(state)` | Propose corrective next steps |

### AgentLoop

| Method | Description |
|---|---|
| `run_loop(agent)` | Execute the full agent loop |
| `handle_step(agent)` | Process one plan step |
| `check_termination(agent)` | Check if the loop should stop |
| `get_iterations()` | Return the total iterations run |

## Examples

See the `examples/` directory:

- `build_autonomous_agent.py` — Full agent setup with tools and memory
- `multi_step_task.py` — Multi-step research and summarization task

## License

MIT License — see [LICENSE](LICENSE) for details.
