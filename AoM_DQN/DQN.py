
import gymnasium as gym
import numpy as np
import random
import torch
from typing import Optional, List, Dict, Any
from AoM_env.AoM_env import make_env_AoM
from AoM_env.env_def import *

# Check for Stable Baselines3
try:
    from stable_baselines3 import DQN
    from stable_baselines3.common.buffers import ReplayBuffer
    from stable_baselines3.common.utils import polyak_update
except ImportError:
    print("Error: stable-baselines3 is not installed. Please install it via 'pip install stable-baselines3'.")
    exit(1)

class AoMConfig:
    """Configuration helper for AoM Environment"""
    NUM_MACHINES = NUM_MACHINES
    NUM_MODELS = NUM_MODELS
    NUM_ESS = NUM_ESS
    
    # Action Space Dimensions
    FT_CHOICES = NUM_MACHINES * NUM_MODELS
    POWER_K_LEVELS = 10
    POWER_N_LEVELS = 10
    ACTION_DIM = FT_CHOICES * POWER_K_LEVELS * POWER_N_LEVELS
    
    # Observation Space Dimensions
    # Per Agent: 
    #   Queue UL (3 features: machine_idx, model_idx, data)
    #   Queue DL (3 features)
    #   Queue FT (3 features)
    #   Global Machine States (NUM_MACHINES * NUM_MODELS features)
    #   One-hot Agent ID (NUM_ESS features)
    OBS_DIM = 3 * 3 + (NUM_MACHINES * NUM_MODELS) + NUM_ESS

class AoMFeatureExtractor:
    """Helper to convert environment observations into flat vectors for the agent."""
    
    @staticmethod
    def flatten_observation(agent_id_idx: int, env_obs: Dict, global_state: List) -> np.ndarray:
        obs_vector = []
        
        # 1. Agent Queues (UL, DL, FT)
        # Each queue: [machine_idx, model_idx, data_amount]
        # We take the first item if available, else 0s.
        agent_key = f'ES{agent_id_idx}'
        agent_data = env_obs[agent_key]
        
        for queue_key, data_key in [('queue_ul', 'data_full'), ('queue_dl', 'data_lora'), ('queue_ft', 'data_samples')]:
            queue = agent_data.get(queue_key, [])
            if queue and len(queue) > 0:
                task = queue[0]
                obs_vector.extend([
                    float(task.get('machine_index', 0)),
                    float(task.get('model_index', 0)),
                    float(task.get(data_key, 0))
                ])
            else:
                obs_vector.extend([0.0, 0.0, 0.0])
                
        # 2. Global Machine States
        # Assuming global_state is a list of numbers
        obs_vector.extend([float(x) for x in global_state])
        
        # 3. Agent ID One-Hot
        one_hot = [0.0] * AoMConfig.NUM_ESS
        one_hot[agent_id_idx] = 1.0
        obs_vector.extend(one_hot)
        
        return np.array(obs_vector, dtype=np.float32)

    @staticmethod
    def decode_action(action_int: int) -> Dict:
        """Decodes integer action into environment format."""
        # Action -> (Choose_FT, Power_K, Power_N)
        # Structure: choose_ft + (power_k * FT_CHOICES) + (power_n * FT_CHOICES * POWER_K_LEVELS) ?
        # No, let's stick to the previous logic but be precise.
        # action = choose_ft + (power_k * FT_CHOICES) + (power_n * FT_CHOICES * 10)
        
        # Reverse logic:
        # choose_ft = action % FT_CHOICES
        # rest = action // FT_CHOICES
        # power_k_idx = rest % 10
        # power_n_idx = rest // 10
        
        choose_ft = action_int % AoMConfig.FT_CHOICES
        rest = action_int // AoMConfig.FT_CHOICES
        power_k_idx = rest % AoMConfig.POWER_K_LEVELS
        power_n_idx = rest // AoMConfig.POWER_K_LEVELS
        
        # Map indices to values
        power_k = MIN_POWER_K + (MAX_POWER_K - MIN_POWER_K) * (power_k_idx / (AoMConfig.POWER_K_LEVELS - 1))
        power_n = MIN_POWER_N + (MAX_POWER_N - MIN_POWER_N) * (power_n_idx / (AoMConfig.POWER_N_LEVELS - 1))
        
        return {
            'choose_ft': int(choose_ft),
            'power_k': float(power_k),
            'power_n': float(power_n)
        }

class DummyAoMEnv(gym.Env):
    """
    Dummy environment to initialize SB3 Agent with correct spaces.
    Not used for actual stepping.
    """
    def __init__(self):
        super().__init__()
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(AoMConfig.OBS_DIM,), dtype=np.float32
        )
        self.action_space = gym.spaces.Discrete(AoMConfig.ACTION_DIM)
        
    def reset(self, **kwargs):
        return np.zeros(AoMConfig.OBS_DIM, dtype=np.float32), {}
    
    def step(self, action):
        return np.zeros(AoMConfig.OBS_DIM, dtype=np.float32), 0.0, False, False, {}

def train_dqn_multi_agent():
    print("Initializing Multi-Agent DQN Training...")
    
    # 1. Setup
    real_env = make_env_AoM()
    dummy_env = DummyAoMEnv()
    
    # Hyperparameters
    TOTAL_TIMESTEPS = 200000
    LEARNING_STARTS = 5000
    TRAIN_FREQ = 4  # Train every 4 steps
    GRADIENT_STEPS = 1
    BATCH_SIZE = 128
    GAMMA = 0.99
    TARGET_UPDATE_INTERVAL = 1000
    
    # Epsilon Greedy Schedule
    EPS_START = 1.0
    EPS_END = 0.05
    EPS_DECAY_STEPS = 50000
    
    # Initialize SB3 DQN Agent
    # We use MlpPolicy. The agent is initialized with the DummyEnv to set up networks.
    model = DQN(
        "MlpPolicy",
        dummy_env,
        learning_rate=1e-4,
        buffer_size=50000,
        learning_starts=LEARNING_STARTS,
        batch_size=BATCH_SIZE,
        gamma=GAMMA,
        train_freq=TRAIN_FREQ,
        gradient_steps=GRADIENT_STEPS,
        target_update_interval=TARGET_UPDATE_INTERVAL,
        verbose=0, # We will print our own logs
        tensorboard_log="./aom_dqn_tensorboard/"
    )
    
    print(f"Observation Dim: {AoMConfig.OBS_DIM}")
    print(f"Action Dim: {AoMConfig.ACTION_DIM}")
    
    # 2. Training Loop
    obs_dict = real_env.reset()
    
    # Extract initial observations
    # env_obs['ESx'] contains queues. machines_info is also inside each ES dict or available?
    # AoM_env.py: env_obs['ES'+str(i)] = { ..., 'machines_info': self.machines_models_state }
    # So we can grab global state from ES0.
    machines_state = obs_dict['ES0']['machines_info']['models_state']
    
    current_obs_list = [
        AoMFeatureExtractor.flatten_observation(i, obs_dict, machines_state)
        for i in range(AoMConfig.NUM_ESS)
    ]
    
    cum_rewards = np.zeros(AoMConfig.NUM_ESS)
    episode_num = 0
    step_num = 0
    
    print("Starting training loop...")
    
    while step_num < TOTAL_TIMESTEPS:
        step_num += 1
        
        # A. Select Actions (Epsilon Greedy)
        current_eps = EPS_END + (EPS_START - EPS_END) * max(0, (EPS_DECAY_STEPS - step_num) / EPS_DECAY_STEPS)
        model.exploration_rate = current_eps
        
        actions_int = []
        actions_env_format = []
        
        for i in range(AoMConfig.NUM_ESS):
            # Predict action using the shared policy
            # predict returns (action, state)
            action, _ = model.predict(current_obs_list[i], deterministic=False)
            action_int = int(action)
            actions_int.append(action_int)
            
            # Decode for environment
            decoded = AoMFeatureExtractor.decode_action(action_int)
            actions_env_format.append([decoded]) # Env expects list of dicts per agent?
            # Env step: choose_action[i] is accessed. 
            # AoM_env.py: choose_ft = choose_action[i][0]['choose_ft']
            # So yes, list of list of dicts.
            
        # B. Step Environment
        # Env step expects a list of actions, one per agent.
        # But wait, AoM_env.py step definition: def step(self, choose_action):
        # choose_action[i][0]['choose_ft']
        # So choose_action should be a list (size NUM_ESS) of lists (size 1) of dicts.
        next_obs_dict, rewards, done, info, ave_AoM = real_env.step(actions_env_format)
        
        # C. Process Transitions
        next_machines_state = next_obs_dict['ES0']['machines_info']['models_state']
        next_obs_list = [
            AoMFeatureExtractor.flatten_observation(i, next_obs_dict, next_machines_state)
            for i in range(AoMConfig.NUM_ESS)
        ]
        
        # D. Store in Replay Buffer
        for i in range(AoMConfig.NUM_ESS):
            # We add each agent's experience independently to the shared buffer
            # Reshape for buffer: (obs_dim,) -> (1, obs_dim) if needed? 
            # SB3 add expects raw arrays.
            # Handle 'done': if the episode is done, it's done for all.
            
            # Important: SB3's replay_buffer.add signature:
            # add(self, obs, next_obs, action, reward, done, infos)
            # Shapes should match what was defined in init.
            
            # We need to construct 'infos' list.
            
            model.replay_buffer.add(
                current_obs_list[i],
                next_obs_list[i],
                actions_int[i],
                rewards[i],
                done,
                [{}] # infos
            )
            
            cum_rewards[i] += rewards[i]

        # E. Train
        if step_num > LEARNING_STARTS and step_num % TRAIN_FREQ == 0:
            model.train(gradient_steps=GRADIENT_STEPS, batch_size=BATCH_SIZE)

        # F. Update State
        current_obs_list = next_obs_list
        
        # G. Handle Episode End
        if done:
            episode_num += 1
            avg_reward = np.mean(cum_rewards)
            if episode_num % 10 == 0:
                print(f"Step: {step_num} | Episode: {episode_num} | Avg Reward: {avg_reward:.2f} | Epsilon: {current_eps:.3f} | AoM: {ave_AoM:.2f}")
                model.logger.record("rollout/ep_rew_mean", avg_reward)
                model.logger.record("rollout/aom_mean", ave_AoM)
                model.logger.dump(step=step_num)
            
            # Reset
            obs_dict = real_env.reset()
            machines_state = obs_dict['ES0']['machines_info']['models_state']
            current_obs_list = [
                AoMFeatureExtractor.flatten_observation(i, obs_dict, machines_state)
                for i in range(AoMConfig.NUM_ESS)
            ]
            cum_rewards = np.zeros(AoMConfig.NUM_ESS)

    # 3. Save
    print("Training finished. Saving model...")
    model.save("aom_dqn_final")
    print("Model saved to aom_dqn_final.zip")

if __name__ == "__main__":
    train_dqn_multi_agent()
