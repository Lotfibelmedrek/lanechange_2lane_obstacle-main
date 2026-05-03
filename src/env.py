import gymnasium as gym
import numpy as np
import traci
import os
import sys
from gymnasium import spaces

class SumoLaneChangeEnv(gym.Env):
    """
    Custom Gymnasium environment for SUMO Lane Change Simulation.
    """
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 30}

    def __init__(self, gui=False, max_steps=1000):
        super(SumoLaneChangeEnv, self).__init__()
        
        self.gui = gui
        self.max_steps = max_steps
        self.step_count = 0
        self.ego_id = "vehAgent"
        
        # Action Space: 0=Keep Lane, 1=Change Left, 2=Change Right
        self.action_space = spaces.Discrete(3)
        
        # Observation Space:
        # [ego_lane (0-1), ego_speed (0-20), dist_obs_current (0-1000), dist_obs_adj (0-1000)]
        # We normalize these for better RL performance, but keep raw for now
        low = np.array([0, 0, 0, 0], dtype=np.float32)
        high = np.array([1, 50, 1000, 1000], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        self.sumo_binary = "sumo-gui" if self.gui else "sumo"
        self.config_path = "data/obstacles.sumocfg"
        self.label = "sim"

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        
        # Close existing simulation if any
        try:
            traci.close()
        except:
            pass

        # Start SUMO
        sumo_cmd = [
            self.sumo_binary,
            "-c", self.config_path,
            "--start", "true",
            "--collision.action", "warn",
            "--xml-validation", "never",
            "--no-step-log", "true",
        ]
        
        if self.gui:
            sumo_cmd.extend(["--delay", "100"]) # Add 100ms delay for demonstration
        else:
             sumo_cmd.extend(["--no-warnings", "true"])
        
        traci.start(sumo_cmd, label=self.label)
        
        # Setup Ego Vehicle
        self.ego_id = "vehAgent"
        traci.vehicle.add(self.ego_id, "r_0", typeID="obstacle", depart=0)
        traci.vehicle.setLaneChangeMode(self.ego_id, 0) # Disable auto lane change
        traci.vehicle.setSpeedMode(self.ego_id, 31) # Enable auto speed control but respect limits
        
        # Run one step to initialize
        traci.simulationStep()
        
        # Stop all other vehicles (obstacles)
        vehicleIDs = list(traci.vehicle.getIDList())
        if self.ego_id in vehicleIDs:
            vehicleIDs.remove(self.ego_id)
        for veh in vehicleIDs:
            traci.vehicle.setLaneChangeMode(veh, 0)
            traci.vehicle.setSpeed(veh, 0)

        return self._get_obs(), {}

    def step(self, action):
        self.step_count += 1
        terminated = False
        truncated = False
        reward = 0
        
        # Apply Action
        # 0: Keep, 1: Left, 2: Right
        current_lane = traci.vehicle.getLaneIndex(self.ego_id)
        
        if action == 1: # Left
            if current_lane < 1: # Assuming 2 lanes (0 and 1)
                traci.vehicle.changeLane(self.ego_id, current_lane + 1, 5)
                reward -= 1 # Penalty for lane change
            else:
                reward -= 5 # Penalty for invalid move
                
        elif action == 2: # Right
            if current_lane > 0:
                traci.vehicle.changeLane(self.ego_id, current_lane - 1, 5)
                reward -= 1 # Penalty for lane change
            else:
                reward -= 5 # Penalty for invalid move
        
        # Step Simulation
        traci.simulationStep()
        
        # Check Collision
        # SUMO removes vehicles on collision usually, or we check collision list
        colliding_vehicles = traci.simulation.getCollidingVehiclesIDList()
        if self.ego_id in colliding_vehicles:
            reward -= 100
            terminated = True
            return self._get_obs(), reward, terminated, truncated, {}

        # Check Success (reached end of road)
        # Assuming road length is ~1000m
        try:
            pos = traci.vehicle.getLanePosition(self.ego_id)
            if pos > 1000: # End of track
                reward += 100
                terminated = True
        except:
            # Vehicle might have left simulation (success) or crashed and removed
            if self.ego_id not in traci.vehicle.getIDList():
                 # If not in collision list but gone, likely success
                 reward += 100
                 terminated = True
            else:
                 terminated = True # Unknown error state

        # Progress Reward
        speed = traci.vehicle.getSpeed(self.ego_id)
        reward += 0.1 * speed
        
        # Max steps truncation
        if self.step_count >= self.max_steps:
            truncated = True

        return self._get_obs(), reward, terminated, truncated, {}

    def _get_obs(self):
        try:
            lane = traci.vehicle.getLaneIndex(self.ego_id)
            speed = traci.vehicle.getSpeed(self.ego_id)
            pos = traci.vehicle.getLanePosition(self.ego_id)
            
            # Find nearest obstacles
            # Simple scan of all vehicles
            # Ideally use traci.vehicle.getLeader but that only checks current lane
            
            dist_current = 1000.0
            dist_adj = 1000.0
            
            all_vehs = traci.vehicle.getIDList()
            for veh in all_vehs:
                if veh == self.ego_id: continue
                
                v_lane = traci.vehicle.getLaneIndex(veh)
                v_pos = traci.vehicle.getLanePosition(veh)
                
                dist = v_pos - pos
                
                if dist > 0: # Only look forward
                    if v_lane == lane:
                        dist_current = min(dist_current, dist)
                    else:
                        dist_adj = min(dist_adj, dist)
            
            return np.array([lane, speed, dist_current, dist_adj], dtype=np.float32)
            
        except:
            return np.zeros(4, dtype=np.float32)

    def close(self):
        traci.close()
