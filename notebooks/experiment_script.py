#!/usr/bin/env python3
"""
Experiment script for the Franka Golf RL environment.
This script can be run in Jupyter notebooks or as a standalone script.
"""

import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
from sai_rl import SAIClient
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor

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
    
    return env

def evaluate_random_policy(env, n_episodes=10):
    """Evaluate a random policy as a baseline."""
    episode_rewards = []
    episode_lengths = []
    success_count = 0
    
    for episode in range(n_episodes):
        obs, info = env.reset()
        episode_reward = 0
        step_count = 0
        
        while True:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            step_count += 1
            
            if terminated or truncated:
                break
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(step_count)
        
        # Check success
        if info.get('success', False):
            success_count += 1
        
        print(f"Episode {episode + 1}: Reward = {episode_reward:.2f}, Steps = {step_count}")
    
    # Summary
    avg_reward = np.mean(episode_rewards)
    avg_length = np.mean(episode_lengths)
    success_rate = success_count / n_episodes
    
    print(f"\nRandom Policy Baseline:")
    print(f"Average Reward: {avg_reward:.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Average Length: {avg_length:.1f} ± {np.std(episode_lengths):.1f}")
    print(f"Success Rate: {success_rate:.1%}")
    
    return episode_rewards, episode_lengths, success_rate

def create_training_environment(use_sai=True, n_envs=1):
    """Create a vectorized environment for training."""
    envs = [lambda: create_environment(use_sai, render_mode=None) for _ in range(n_envs)]
    vec_env = DummyVecEnv(envs)
    
    # Normalize observations and rewards
    vec_env = VecNormalize(
        vec_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0
    )
    
    return vec_env

def train_sac_agent(env, total_timesteps=50000):
    """Train a SAC agent."""
    print("Creating SAC agent...")
    
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        buffer_size=100000,
        learning_starts=1000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        verbose=1,
        tensorboard_log="./logs"
    )
    
    print("Starting training...")
    model.learn(total_timesteps=total_timesteps, progress_bar=True)
    
    print("Training completed!")
    return model

def evaluate_trained_agent(model, env, n_episodes=10):
    """Evaluate the trained SAC agent."""
    episode_rewards = []
    episode_lengths = []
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
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(step_count)
        
        # Check success
        if hasattr(info, '__len__') and len(info) > 0:
            success = info[0].get('success', False)
        else:
            success = info.get('success', False)
        
        if success:
            success_count += 1
        
        print(f"Episode {episode + 1}: Reward = {episode_reward:.2f}, Steps = {step_count}")
    
    # Summary
    avg_reward = np.mean(episode_rewards)
    avg_length = np.mean(episode_lengths)
    success_rate = success_count / n_episodes
    
    print(f"\nTrained SAC Agent:")
    print(f"Average Reward: {avg_reward:.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Average Length: {avg_length:.1f} ± {np.std(episode_lengths):.1f}")
    print(f"Success Rate: {success_rate:.1%}")
    
    return episode_rewards, episode_lengths, success_rate

def plot_comparison(random_results, trained_results):
    """Plot comparison between random and trained performance."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Reward comparison
    ax1.boxplot([random_results[0], trained_results[0]], labels=['Random', 'SAC'])
    ax1.set_title('Episode Rewards Comparison')
    ax1.set_ylabel('Total Reward')
    ax1.grid(True, alpha=0.3)
    
    # Episode length comparison
    ax2.boxplot([random_results[1], trained_results[1]], labels=['Random', 'SAC'])
    ax2.set_title('Episode Lengths Comparison')
    ax2.set_ylabel('Steps')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Success rate comparison
    print(f"\nSuccess Rate Comparison:")
    print(f"Random Policy: {random_results[2]:.1%}")
    print(f"Trained SAC: {trained_results[2]:.1%}")
    print(f"Improvement: {100 * (trained_results[2] - random_results[2]):.1f} percentage points")

def main():
    """Main experiment function."""
    print("=" * 60)
    print("Franka Golf RL Experiments")
    print("=" * 60)
    
    # Set random seed
    np.random.seed(42)
    
    # 1. Test environment creation
    print("\n1. Testing environment creation...")
    env = create_environment(use_sai=True, render_mode=None)
    print(f"Action space: {env.action_space}")
    print(f"Observation space: {env.observation_space}")
    
    # 2. Evaluate random policy baseline
    print("\n2. Evaluating random policy baseline...")
    random_results = evaluate_random_policy(env, n_episodes=5)
    env.close()
    
    # 3. Create training environment
    print("\n3. Creating training environment...")
    train_env = create_training_environment(use_sai=True, n_envs=1)
    eval_env = create_training_environment(use_sai=True, n_envs=1)
    
    # 4. Train SAC agent
    print("\n4. Training SAC agent...")
    model = train_sac_agent(train_env, total_timesteps=50000)
    
    # 5. Evaluate trained agent
    print("\n5. Evaluating trained SAC agent...")
    trained_results = evaluate_trained_agent(model, eval_env, n_episodes=5)
    
    # 6. Performance comparison
    print("\n6. Performance comparison...")
    plot_comparison(random_results, trained_results)
    
    # 7. Save model
    print("\n7. Saving model...")
    model_path = "./results/franka_golf_sac_experiment"
    model.save(model_path)
    print(f"Model saved to {model_path}")
    
    # Clean up
    train_env.close()
    eval_env.close()
    
    print("\nExperiment completed!")

if __name__ == "__main__":
    main()
