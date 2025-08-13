#!/usr/bin/env python3
"""
Test script for the Franka Golf environment.
This script creates the environment and runs a few random actions to verify everything works.
"""

import numpy as np
import gymnasium as gym
from sai_rl import SAIClient

def test_sai_environment():
    """Test the SAI environment creation and basic functionality."""
    try:
        print("Testing SAI environment...")
        sai = SAIClient(comp_id="franka-ml-hiring")
        env = sai.make_env()
        print("✓ SAI environment created successfully")
        
        # Test basic environment properties
        print(f"Action space: {env.action_space}")
        print(f"Observation space: {env.observation_space}")
        
        # Test reset
        obs, info = env.reset()
        print(f"✓ Environment reset successful")
        print(f"Observation shape: {obs.shape}")
        
        # Test random actions
        for i in range(10):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            print(f"Step {i+1}: Reward = {reward:.4f}, Terminated = {terminated}, Truncated = {truncated}")
            
            if terminated or truncated:
                obs, info = env.reset()
                print("Environment reset after episode end")
        
        env.close()
        print("✓ SAI environment test completed successfully")
        return True
        
    except Exception as e:
        print(f"✗ SAI environment test failed: {e}")
        return False

def test_gymnasium_environment():
    """Test the gymnasium environment creation and basic functionality."""
    try:
        print("\nTesting Gymnasium environment...")
        env = gym.make("FrankaIkGolfCourseEnv-v0", render_mode="human")
        print("✓ Gymnasium environment created successfully")
        
        # Test basic environment properties
        print(f"Action space: {env.action_space}")
        print(f"Observation space: {env.observation_space}")
        
        # Test reset
        obs, info = env.reset()
        print(f"✓ Environment reset successful")
        print(f"Observation shape: {obs.shape}")
        
        # Test random actions
        for i in range(10):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            print(f"Step {i+1}: Reward = {reward:.4f}, Terminated = {terminated}, Truncated = {truncated}")
            
            if terminated or truncated:
                obs, info = env.reset()
                print("Environment reset after episode end")
        
        env.close()
        print("✓ Gymnasium environment test completed successfully")
        return True
        
    except Exception as e:
        print(f"✗ Gymnasium environment test failed: {e}")
        return False

def main():
    """Main test function."""
    print("=" * 50)
    print("Franka Golf Environment Test")
    print("=" * 50)
    
    # Test both environment creation methods
    sai_success = test_sai_environment()
    gym_success = test_gymnasium_environment()
    
    print("\n" + "=" * 50)
    print("Test Summary")
    print("=" * 50)
    print(f"SAI Environment: {'✓ PASSED' if sai_success else '✗ FAILED'}")
    print(f"Gymnasium Environment: {'✓ PASSED' if gym_success else '✗ FAILED'}")
    
    if sai_success or gym_success:
        print("\n🎉 At least one environment is working! You can proceed with training.")
    else:
        print("\n❌ Both environments failed. Please check your installation.")

if __name__ == "__main__":
    main()
