"""
Entrypoint for the lane change simulation project.
"""
import sys
import argparse
from pathlib import Path

# Add src directory to path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

from train import train, evaluate, compare

def main():
    parser = argparse.ArgumentParser(description="Lane Change RL Project")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "eval", "compare"], help="Mode: train, eval, or compare")
    parser.add_argument("--model", type=str, default="dqn", choices=["dqn", "qlearning"], help="Model type: dqn or qlearning")
    parser.add_argument("--episodes", type=int, default=100, help="Number of episodes")
    parser.add_argument("--gui", action="store_true", help="Enable SUMO GUI")
    
    args = parser.parse_args()
    
    if args.mode == "train":
        train(model_type=args.model, episodes=args.episodes, gui=args.gui)
    elif args.mode == "compare":
        compare(episodes=args.episodes)
    else:
        evaluate(model_type=args.model, episodes=args.episodes, gui=args.gui)

if __name__ == "__main__":
    main()
