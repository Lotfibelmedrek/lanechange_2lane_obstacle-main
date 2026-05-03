import numpy as np
import pickle
import os

class QLearningAgent:
    def __init__(self, action_space_size, learning_rate=0.1, discount_factor=0.99, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01):
        self.action_space_size = action_space_size
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.q_table = {}

    def _discretize_state(self, state):
        # State: [lane, speed, dist_current, dist_adj]
        lane = int(state[0])
        
        # Binning distances: 0-20 (Critical), 20-50 (Close), 50-100 (Medium), >100 (Far)
        def bin_dist(d):
            if d < 20: return 0
            if d < 50: return 1
            if d < 100: return 2
            return 3
            
        d_curr = bin_dist(state[2])
        d_adj = bin_dist(state[3])
        
        # Ignore speed for Q-table simplicity to reduce state space size
        return (lane, d_curr, d_adj)

    def get_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.action_space_size)
        
        state_key = self._discretize_state(state)
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.action_space_size)
            
        return np.argmax(self.q_table[state_key])

    def update(self, state, action, reward, next_state, done):
        state_key = self._discretize_state(state)
        next_state_key = self._discretize_state(next_state)
        
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.action_space_size)
        if next_state_key not in self.q_table:
            self.q_table[next_state_key] = np.zeros(self.action_space_size)
            
        target = reward
        if not done:
            target += self.gamma * np.max(self.q_table[next_state_key])
            
        self.q_table[state_key][action] += self.lr * (target - self.q_table[state_key][action])
        
        if done:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(self.q_table, f)

    def load(self, path):
        with open(path, 'rb') as f:
            self.q_table = pickle.load(f)
