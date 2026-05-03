import matplotlib.pyplot as plt
import numpy as np
import os
import datetime
import contextlib
import io
import shutil
import toml
from tqdm import tqdm
from src.env import SumoLaneChangeEnv
from src.q_learning import QLearningAgent
from src.dqn import DQNAgent

def save_run_info(output_dir, model_type, episodes, rewards):
    """Save run information to a TOML file."""
    info = {
        "run_info": {
            "date": datetime.datetime.now().isoformat(),
            "model_type": model_type,
            "episodes": episodes,
        },
        "results": {
            "average_reward": float(np.mean(rewards)),
            "max_reward": float(np.max(rewards)),
            "min_reward": float(np.min(rewards)),
            "final_reward": float(rewards[-1]),
        }
    }
    
    with open(os.path.join(output_dir, "run_info.toml"), "w") as f:
        toml.dump(info, f)

def train(model_type="dqn", episodes=100, gui=False, output_dir=None):
    # Create output dir if not provided (standalone training)
    if output_dir is None:
        timestamp = datetime.datetime.now().strftime("%d-%m-%Y_%I-%M-%p_train")
        output_dir = os.path.join("output", timestamp)
    
    models_dir = os.path.join(output_dir, "models")
    graphs_dir = os.path.join(output_dir, "graphs")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(graphs_dir, exist_ok=True)
    
    env = SumoLaneChangeEnv(gui=gui)
    
    if model_type == "qlearning":
        agent = QLearningAgent(action_space_size=env.action_space.n)
        model_name = "q_learning.pkl"
    else:
        agent = DQNAgent(state_dim=env.observation_space.shape[0], action_dim=env.action_space.n)
        model_name = "dqn.pth"
        
    save_path = os.path.join(models_dir, model_name)
        
    rewards_history = []
    
    # Use tqdm for progress bar
    pbar = tqdm(range(episodes), desc=f"Training {model_type.upper()}", unit="episode")
    
    for episode in pbar:
        # Suppress stdout to hide "Retrying in 1 seconds" from traci
        with contextlib.redirect_stdout(io.StringIO()):
            state, _ = env.reset()
            
        total_reward = 0
        done = False
        truncated = False
        
        while not (done or truncated):
            action = agent.get_action(state)
            next_state, reward, done, truncated, _ = env.step(action)
            
            agent.update(state, action, reward, next_state, done or truncated)
            
            state = next_state
            total_reward += reward
            
        if model_type == "dqn" and episode % 10 == 0:
            agent.update_target_network()
            
        rewards_history.append(total_reward)
        
        # Update progress bar description with latest stats
        pbar.set_postfix({"Reward": f"{total_reward:.2f}", "Epsilon": f"{agent.epsilon:.2f}"})
        
    agent.save(save_path)
    
    # Also save to models/ for easy evaluation access
    os.makedirs("models", exist_ok=True)
    shutil.copy(save_path, os.path.join("models", model_name))
    
    env.close()
    
    # Save run info
    save_run_info(output_dir, model_type, episodes, rewards_history)
    
    # Plot results
    plt.figure(figsize=(12, 6))
    plt.plot(rewards_history, label="Reward", alpha=0.6)
    
    # Add moving average
    window = max(1, int(episodes/10))
    if len(rewards_history) >= window:
        avg_rewards = np.convolve(rewards_history, np.ones(window)/window, mode='valid')
        plt.plot(range(window-1, len(rewards_history)), avg_rewards, label=f"Moving Avg ({window})", linewidth=2, color='red')
        
    plt.title(f"{model_type.upper()} Training Rewards")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(graphs_dir, f"{model_type}_rewards.png"))
    print(f"Training finished. Model saved to {save_path}")
    return rewards_history

def compare(episodes=100):
    timestamp = datetime.datetime.now().strftime("%d-%m-%Y_%I-%M-%p_compare")
    output_dir = os.path.join("output", timestamp)
    graphs_dir = os.path.join(output_dir, "graphs")
    os.makedirs(graphs_dir, exist_ok=True)
    
    print(f"Starting comparison... Output directory: {output_dir}")
    
    # Train Q-Learning
    q_rewards = train(model_type="qlearning", episodes=episodes, gui=False, output_dir=output_dir)
    
    # Train DQN
    dqn_rewards = train(model_type="dqn", episodes=episodes, gui=False, output_dir=output_dir)
    
    # Plot comparison
    plt.figure(figsize=(12, 6))
    plt.plot(q_rewards, label="Q-Learning", alpha=0.4)
    plt.plot(dqn_rewards, label="DQN", alpha=0.4)
    
    # Calculate moving averages for smoother lines
    window = max(1, int(episodes/10))
    if len(q_rewards) >= window:
        q_avg = np.convolve(q_rewards, np.ones(window)/window, mode='valid')
        dqn_avg = np.convolve(dqn_rewards, np.ones(window)/window, mode='valid')
        plt.plot(range(window-1, len(q_rewards)), q_avg, label=f"Q-Learning (Avg {window})", linewidth=2)
        plt.plot(range(window-1, len(dqn_rewards)), dqn_avg, label=f"DQN (Avg {window})", linewidth=2)
    
    plt.title("Q-Learning vs DQN Performance Comparison")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(graphs_dir, "comparison.png"))
    print(f"Comparison finished. Plot saved to {graphs_dir}/comparison.png")

def evaluate(model_type="dqn", episodes=10, gui=True):
    env = SumoLaneChangeEnv(gui=gui)
    
    if model_type == "qlearning":
        agent = QLearningAgent(action_space_size=env.action_space.n, epsilon=0.0)
        load_path = "models/q_learning.pkl"
    else:
        agent = DQNAgent(state_dim=env.observation_space.shape[0], action_dim=env.action_space.n, epsilon=0.0)
        load_path = "models/dqn.pth"
        
    if os.path.exists(load_path):
        agent.load(load_path)
        print(f"Loaded model from {load_path}")
    else:
        print(f"No model found at {load_path}, running with random agent.")
        
    pbar = tqdm(range(episodes), desc=f"Evaluating {model_type.upper()}", unit="episode")
    
    for episode in pbar:
        # Suppress stdout to hide "Retrying in 1 seconds" from traci
        with contextlib.redirect_stdout(io.StringIO()):
            state, _ = env.reset()
            
        total_reward = 0
        done = False
        truncated = False
        
        while not (done or truncated):
            action = agent.get_action(state)
            next_state, reward, done, truncated, _ = env.step(action)
            state = next_state
            total_reward += reward
            
            # If GUI is on, we might want to slow down slightly more or print info
            # But the env delay handles the visual speed
            
        pbar.set_postfix({"Reward": f"{total_reward:.2f}"})
        
    env.close()
