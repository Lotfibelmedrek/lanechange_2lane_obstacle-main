# Project Commands

This project uses `uv` to manage dependencies and run the simulation. Below are the available commands.

## Training

Train a specific RL model.

### Example 1: Train DQN
```bash
uv run entrypoint.py --mode train --model dqn --episodes 100
```

### Example 2: Train Q-Learning
```bash
uv run entrypoint.py --mode train --model qlearning --episodes 500
```

*   `--model`: Choose between `dqn` (Deep Q-Network) or `qlearning` (Tabular Q-Learning).
*   `--episodes`: Number of training episodes.

## Evaluation

Watch a trained agent drive in the SUMO GUI.

### Example 1: Evaluate DQN
```bash
uv run entrypoint.py --mode eval --model dqn --gui
```

### Example 2: Evaluate Q-Learning
```bash
uv run entrypoint.py --mode eval --model qlearning --gui
```

*   `--gui`: Opens the SUMO graphical interface to visualize the simulation.
*   `--model`: The model to load (must have been trained previously).

## Comparison

Train both models and compare their performance.

```bash
uv run entrypoint.py --mode compare --episodes 100
```
*   Trains both `dqn` and `qlearning` from scratch.
*   Generates a comparison plot in the output folder.

## Help

Show all available options.

```bash
uv run entrypoint.py --help
```
