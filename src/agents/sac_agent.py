"""
SAC (Soft Actor-Critic) agent implementation for the Franka Golf environment.
This agent is designed to handle the continuous action space and complex reward structure.
"""

import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import VecEnv
from stable_baselines3.common.callbacks import BaseCallback
from typing import Dict, Any, Optional

class FrankaGolfSACAgent:
    """SAC agent specifically designed for the Franka Golf environment."""
    
    def __init__(
        self,
        env: VecEnv,
        learning_rate: float = 3e-4,
        buffer_size: int = 1000000,
        learning_starts: int = 1000,
        batch_size: int = 256,
        tau: float = 0.005,
        gamma: float = 0.99,
        train_freq: int = 1,
        gradient_steps: int = 1,
        verbose: int = 1
    ):
        """
        Initialize the Franka Golf SAC agent.
        
        Args:
            env: Vectorized environment
            learning_rate: Learning rate for the optimizer
            buffer_size: Size of the replay buffer
            learning_starts: Number of steps before learning starts
            batch_size: Batch size for training
            tau: Soft update coefficient for target networks
            gamma: Discount factor
            train_freq: Frequency of training updates
            gradient_steps: Number of gradient steps per update
            verbose: Verbosity level
        """
        self.env = env
        
        # Create SAC model with custom parameters
        self.model = SAC(
            "MlpPolicy",
            env,
            learning_rate=learning_rate,
            buffer_size=buffer_size,
            learning_starts=learning_starts,
            batch_size=batch_size,
            tau=tau,
            gamma=gamma,
            train_freq=train_freq,
            gradient_steps=gradient_steps,
            verbose=verbose,
            tensorboard_log="./logs"
        )
        
        # Training statistics
        self.training_stats = {
            "episode_rewards": [],
            "episode_lengths": [],
            "success_rate": [],
            "grasp_success_rate": [],
            "hit_success_rate": []
        }
    
    def train(self, total_timesteps: int, callback: Optional[BaseCallback] = None):
        """Train the agent."""
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            progress_bar=True
        )
    
    def predict(self, observation: np.ndarray, deterministic: bool = True):
        """Predict action for given observation."""
        return self.model.predict(observation, deterministic=deterministic)
    
    def save(self, path: str):
        """Save the trained model."""
        self.model.save(path)
    
    def load(self, path: str):
        """Load a trained model."""
        self.model = SAC.load(path, env=self.env)
    
    def evaluate(self, n_episodes: int = 10, render: bool = False):
        """Evaluate the agent's performance."""
        episode_rewards = []
        episode_lengths = []
        success_count = 0
        grasp_success_count = 0
        hit_success_count = 0
        
        for episode in range(n_episodes):
            obs = self.env.reset()
            episode_reward = 0
            step_count = 0
            grasped = False
            hit_ball = False
            
            while True:
                action, _ = self.predict(obs, deterministic=True)
                obs, reward, done, info = self.env.step(action)
                
                episode_reward += reward[0] if hasattr(reward, '__len__') else reward
                step_count += 1
                
                # Track sub-task success
                if hasattr(info, '__len__') and len(info) > 0:
                    episode_info = info[0]
                else:
                    episode_info = info
                
                # Check if club was grasped
                if episode_info.get('robot_grasped_club', False) and not grasped:
                    grasped = True
                    grasp_success_count += 1
                
                # Check if ball was hit
                if episode_info.get('robot_hit_ball_with_club', False) and not hit_ball:
                    hit_ball = True
                    hit_success_count += 1
                
                if done[0] if hasattr(done, '__len__') else done:
                    break
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(step_count)
            
            # Check if episode was successful (ball in hole)
            if hasattr(info, '__len__') and len(info) > 0:
                success = info[0].get('success', False)
            else:
                success = info.get('success', False)
            
            if success:
                success_count += 1
            
            print(f"Episode {episode + 1}: Reward = {episode_reward:.2f}, "
                  f"Steps = {step_count}, Success = {success}, "
                  f"Grasped = {grasped}, Hit = {hit_ball}")
        
        # Calculate statistics
        avg_reward = np.mean(episode_rewards)
        avg_length = np.mean(episode_lengths)
        success_rate = success_count / n_episodes
        grasp_success_rate = grasp_success_count / n_episodes
        hit_success_rate = hit_success_count / n_episodes
        
        print(f"\nEvaluation Summary:")
        print(f"Average Reward: {avg_reward:.2f} ± {np.std(episode_rewards):.2f}")
        print(f"Average Length: {avg_length:.1f} ± {np.std(episode_lengths):.1f}")
        print(f"Success Rate: {success_rate:.1%}")
        print(f"Grasp Success Rate: {grasp_success_rate:.1%}")
        print(f"Hit Success Rate: {hit_success_rate:.1%}")
        
        # Update training stats
        self.training_stats["episode_rewards"].extend(episode_rewards)
        self.training_stats["episode_lengths"].extend(episode_lengths)
        self.training_stats["success_rate"].append(success_rate)
        self.training_stats["grasp_success_rate"].append(grasp_success_rate)
        self.training_stats["hit_success_rate"].append(hit_success_rate)
        
        return {
            "episode_rewards": episode_rewards,
            "episode_lengths": episode_lengths,
            "success_rate": success_rate,
            "grasp_success_rate": grasp_success_rate,
            "hit_success_rate": hit_success_rate
        }
    
    def get_training_stats(self):
        """Get training statistics."""
        return self.training_stats.copy()

class FrankaGolfCallback(BaseCallback):
    """Custom callback for tracking Franka Golf specific metrics."""
    
    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.success_count = 0
        self.total_episodes = 0
    
    def _on_step(self) -> bool:
        """Called after each step."""
        return True
    
    def _on_rollout_end(self) -> None:
        """Called at the end of a rollout."""
        # This would be implemented to track episode-level metrics
        pass

def create_franka_golf_agent(
    env: VecEnv,
    config: Optional[Dict[str, Any]] = None
) -> FrankaGolfSACAgent:
    """
    Create a Franka Golf SAC agent with default or custom configuration.
    
    Args:
        env: Vectorized environment
        config: Optional configuration dictionary
        
    Returns:
        Configured FrankaGolfSACAgent
    """
    if config is None:
        config = {}
    
    # Default configuration optimized for Franka Golf
    default_config = {
        "learning_rate": 3e-4,
        "buffer_size": 1000000,
        "learning_starts": 1000,
        "batch_size": 256,
        "tau": 0.005,
        "gamma": 0.99,
        "train_freq": 1,
        "gradient_steps": 1,
        "verbose": 1
    }
    
    # Update with custom config
    default_config.update(config)
    
    return FrankaGolfSACAgent(env, **default_config)
