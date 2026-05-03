# Lane Change 2-Lane Obstacle Simulation

A lane change simulation project using SUMO (Simulation of Urban Mobility) with obstacle avoidance.

## Running the Project

```bash
uv run entrypoint.py
```

## About uv

Regarding your question: **No, the `.venv` folder is not required to be manually managed with `uv`**. 

When you use `uv run`, it automatically:
- Creates and manages a virtual environment in the background
- Handles all dependencies
- No need to manually activate with `source .venv/bin/activate`

The `.venv` is auto-managed by uv, so you don't need to worry about it.
