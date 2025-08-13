#!/usr/bin/env python3
"""
Training script for the Franka Golf environment using SAC (Soft Actor-Critic).
This script trains an agent to control the Franka arm to play golf.
"""

import os
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure
import gymnasium as gym
from sai_rl import SAIClient

def create_environment(use_sai=True, render_mode=None):
    """Create the Franka Golf environment."""
    if use_sai:
        try:
            sai = SAIClient(comp_id="franka-ml-hiring")
            env = sai.make_env()
            print("✓ Using SAI environment")
        except Exception as e:
            print(f"SAI environment failed: {e}, falling back to gymnasium")
            env = gym.make("FrankaIkGolfCourseEnv-v0", render_mode=render_mode)
    else:
        env = gym.make("FrankaIkGolfCourseEnv-v0", render_mode=render_mode)
    
    # Wrap with Monitor for logging
    env = Monitor(env)
    return env

def create_vectorized_environment(use_sai=True, n_envs=1):
    """Create a vectorized environment for training."""
    envs = [lambda: create_environment(use_sai, render_mode=None) for _ in range(n_envs)]
    vec_env = DummyVecEnv(envs)
    
    # Normalize observations and rewards for better training stability
    vec_env = VecNormalize(
        vec_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0
    )
    
    return vec_env

def train_sac_agent(
    total_timesteps=1000000,
    learning_rate=3e-4,
    buffer_size=1000000,
    learning_starts=100,
    batch_size=256,
    tau=0.005,
    gamma=0.99,
    train_freq=1,
    gradient_steps=1,
    use_sai=True,
    save_dir="./results"
):
    """Train a SAC agent on the Franka Golf environment."""
    
    # Create directories
    os.makedirs(save_dir, exist_ok=True)
    model_dir = os.path.join(save_dir, "models")
    log_dir = os.path.join(save_dir, "logs")
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    
    # Create environment
    print("Creating environment...")
    env = create_vectorized_environment(use_sai=use_sai)
    
    # Create evaluation environment
    eval_env = create_vectorized_environment(use_sai=use_sai)
    
    # Configure logger
    configure(log_dir, ["stdout", "csv", "tensorboard"])
    
    # Create SAC model
    print("Creating SAC model...")
    model = SAC(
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
        verbose=1,
        tensorboard_log=log_dir
    )
    
    # Create callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=max(10000 // env.num_envs, 1),
        save_path=model_dir,
        name_prefix="franka_golf_sac"
    )
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=model_dir,
        log_path=log_dir,
        eval_freq=max(5000 // env.num_envs, 1),
        n_eval_episodes=5,
        deterministic=True,
        render=False
    )
    
    # Train the agent
    print(f"Starting training for {total_timesteps} timesteps...")
    model.learn(
        total_timesteps=total_timesteps,
        callback=[checkpoint_callback, eval_callback],
        progress_bar=True
    )
    
    # Save final model
    final_model_path = os.path.join(model_dir, "franka_golf_sac_final")
    model.save(final_model_path)
    print(f"Final model saved to {final_model_path}")
    
    # Save environment normalization
    env.save(os.path.join(model_dir, "vec_normalize.pkl"))
    
    # Close environments
    env.close()
    eval_env.close()
    
    return model

def evaluate_agent(model_path, env_path, n_episodes=10, render=True):
    """Evaluate a trained agent."""
    print(f"Loading model from {model_path}")
    
    # Load model
    model = SAC.load(model_path)
    
    # Load environment normalization
    if os.path.exists(env_path):
        env = VecNormalize.load(env_path, create_vectorized_environment())
        env.training = False
        env.norm_reward = False
    else:
        env = create_vectorized_environment(render_mode="human" if render else None)
    
    # Evaluation loop
    total_rewards = []
    success_count = 0
    
    for episode in range(n_episodes):
        obs = env.reset()
        episode_reward = 0
        step_count = 0
        
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            episode_reward += reward[0] if hasattr(reward, '__len__') else reward
            step_count += 1
            
            if done[0] if hasattr(done, '__len__') else done:
                break
        
        total_rewards.append(episode_reward)
        
        # Check if episode was successful (ball in hole)
        if hasattr(info, '__len__') and len(info) > 0:
            success = info[0].get('success', False)
        else:
            success = info.get('success', False)
        
        if success:
            success_count += 1
        
        print(f"Episode {episode + 1}: Reward = {episode_reward:.2f}, Steps = {step_count}, Success = {success}")
    
    env.close()
    
    # Print summary
    print(f"\nEvaluation Summary:")
    print(f"Average Reward: {np.mean(total_rewards):.2f} ± {np.std(total_rewards):.2f}")
    print(f"Success Rate: {success_count}/{n_episodes} ({100 * success_count / n_episodes:.1f}%)")
    
    return total_rewards, success_count

def main():
    """Main training function."""
    print("=" * 60)
    print("Franka Golf RL Training")
    print("=" * 60)
    
    # Training parameters
    config = {
        "total_timesteps": 500000,  # Start with fewer timesteps for testing
        "learning_rate": 3e-4,
        "buffer_size": 1000000,
        "learning_starts": 1000,
        "batch_size": 256,
        "tau": 0.005,
        "gamma": 0.99,
        "train_freq": 1,
        "gradient_steps": 1,
        "use_sai": True,
        "save_dir": "./results"
    }
    
    print("Training Configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    # Train the agent
    print("\nStarting training...")
    model = train_sac_agent(**config)
    
    # Evaluate the trained agent
    print("\nEvaluating trained agent...")
    model_path = os.path.join(config["save_dir"], "models", "franka_golf_sac_final")
    env_path = os.path.join(config["save_dir"], "models", "vec_normalize.pkl")
    
    if os.path.exists(model_path):
        evaluate_agent(model_path, env_path, n_episodes=5, render=True)
    else:
        print("Model not found for evaluation")

if __name__ == "__main__":
    main()
