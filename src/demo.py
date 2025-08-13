#!/usr/bin/env python3
"""
Demo script for the Franka Golf RL agent.
This script loads a trained agent and demonstrates its golf-playing abilities.
"""

import os
import numpy as np
import gymnasium as gym
from sai_rl import SAIClient
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

def create_demo_environment(use_sai=True, render_mode="human"):
    """Create environment for demonstration."""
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

def load_trained_agent(model_path, env):
    """Load a trained SAC agent."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")
    
    print(f"Loading trained agent from {model_path}")
    model = SAC.load(model_path, env=env)
    return model

def run_demo_episode(env, agent, max_steps=1000):
    """Run a single demo episode."""
    obs, info = env.reset()
    total_reward = 0
    step_count = 0
    
    # Track sub-task progress
    grasped_club = False
    hit_ball = False
    ball_in_hole = False
    
    print("Starting demo episode...")
    print("Goal: Grasp club → Hit ball → Guide ball to hole")
    
    while step_count < max_steps:
        # Get action from agent
        action, _ = agent.predict(obs, deterministic=True)
        
        # Take step in environment
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        step_count += 1
        
        # Track progress
        if info.get('robot_grasped_club', False) and not grasped_club:
            grasped_club = True
            print(f"🎯 Step {step_count}: Club grasped successfully!")
        
        if info.get('robot_hit_ball_with_club', False) and not hit_ball:
            hit_ball = True
            print(f"🏌️ Step {step_count}: Ball hit with club!")
        
        if info.get('success', False) and not ball_in_hole:
            ball_in_hole = True
            print(f"🏆 Step {step_count}: BALL IN HOLE! Task completed!")
            break
        
        # Check for failure conditions
        if info.get('club_dropped', False):
            print(f"❌ Step {step_count}: Club dropped! Episode failed.")
            break
        
        if info.get('ball_passed_hole', False):
            print(f"❌ Step {step_count}: Ball overshot the hole! Episode failed.")
            break
        
        # Print progress every 50 steps
        if step_count % 50 == 0:
            print(f"Step {step_count}: Reward = {total_reward:.2f}, "
                  f"Grasped = {grasped_club}, Hit = {hit_ball}, "
                  f"Success = {ball_in_hole}")
        
        if terminated or truncated:
            break
    
    # Episode summary
    print(f"\nEpisode Summary:")
    print(f"Total Steps: {step_count}")
    print(f"Total Reward: {total_reward:.2f}")
    print(f"Club Grasped: {grasped_club}")
    print(f"Ball Hit: {hit_ball}")
    print(f"Ball in Hole: {ball_in_hole}")
    
    if ball_in_hole:
        print("🎉 SUCCESS! The agent completed the golf task!")
    else:
        print("💪 Good effort! The agent made progress but didn't complete the task.")
    
    return {
        "total_reward": total_reward,
        "step_count": step_count,
        "grasped_club": grasped_club,
        "hit_ball": hit_ball,
        "ball_in_hole": ball_in_hole
    }

def main():
    """Main demo function."""
    print("=" * 60)
    print("Franka Golf RL Demo")
    print("=" * 60)
    
    # Configuration
    use_sai = True
    model_path = "./results/models/franka_golf_sac_final"
    n_episodes = 3
    
    # Create environment
    print("Creating environment...")
    env = create_demo_environment(use_sai=use_sai, render_mode="human")
    
    # Check if trained model exists
    if os.path.exists(model_path):
        print(f"Found trained model at {model_path}")
        
        # Load trained agent
        agent = load_trained_agent(model_path, env)
        
        # Run demo episodes
        print(f"\nRunning {n_episodes} demo episodes...")
        episode_results = []
        
        for episode in range(n_episodes):
            print(f"\n{'='*40}")
            print(f"Demo Episode {episode + 1}/{n_episodes}")
            print(f"{'='*40}")
            
            result = run_demo_episode(env, agent)
            episode_results.append(result)
            
            if episode < n_episodes - 1:
                input("\nPress Enter to continue to next episode...")
        
        # Summary
        print(f"\n{'='*60}")
        print("Demo Summary")
        print(f"{'='*60}")
        
        success_count = sum(1 for r in episode_results if r["ball_in_hole"])
        avg_reward = np.mean([r["total_reward"] for r in episode_results])
        avg_steps = np.mean([r["step_count"] for r in episode_results])
        
        print(f"Episodes Completed: {n_episodes}")
        print(f"Success Rate: {success_count}/{n_episodes} ({100 * success_count / n_episodes:.1f}%)")
        print(f"Average Reward: {avg_reward:.2f}")
        print(f"Average Steps: {avg_steps:.1f}")
        
    else:
        print(f"No trained model found at {model_path}")
        print("Please train an agent first using:")
        print("  python src/train_agent.py")
        
        # Run random actions demo
        print("\nRunning random actions demo instead...")
        env = create_demo_environment(use_sai=use_sai, render_mode="human")
        
        obs, info = env.reset()
        for step in range(100):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            
            if terminated or truncated:
                obs, info = env.reset()
                break
    
    env.close()
    print("\nDemo completed!")

if __name__ == "__main__":
    main()
