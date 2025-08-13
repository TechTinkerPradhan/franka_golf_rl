# Franka Golf RL

A reinforcement learning project for the Franka Golf environment from SAI (Sports AI). This project implements agents to control a 7-DOF Franka robotic arm to play mini-golf by grasping a club and hitting a ball into a hole.

## Environment Description

The Franka Golf environment tasks a Franka 7-DOF robotic arm with:
- Grasping a golf club with precise manipulation
- Maintaining grip while swinging
- Striking a golf ball with dynamic control
- Guiding the ball toward a designated hole with spatial reasoning

## Action Space
- **Shape**: (7,) continuous vector
- **Components**:
  - Indices 0-2: End-effector position deltas (Δx, Δy, Δz) in meters
  - Indices 3-5: End-effector orientation deltas (Δroll, Δpitch, Δyaw) in radians
  - Index 6: Gripper control (-1 for close, 1 for open)

## Observation Space
- **Shape**: (31,) vector containing:
  - Joint positions (9): 7-DOF arm + 2 gripper joints
  - Joint velocities (9): 7-DOF arm + 2 gripper joints
  - Ball position (3): [x, y, z] coordinates
  - Club position (3): [x, y, z] coordinates
  - Club orientation (4): [w, x, y, z] quaternion
  - Hole position (3): [x, y, z] coordinates

## Reward Function

The reward combines multiple components:
- **End-effector positioning**: Encourages moving close to club grip (weight: 1.0)
- **Alignment**: Promotes proper orientation alignment (weight: 2.0)
- **Grasping**: Rewards successful club grasping (weight: 5.0)
- **Ball movement**: Incentivizes moving ball toward hole (weight: 10.0)
- **Success**: Large reward for ball in hole (weight: 20.0)
- **Penalties**: For excessive joint velocities, dropped club, and overshooting

## Installation

1. Install SAI CLI (recommended):
   ```bash
   # macOS/Linux
   brew tap arenax-labs/tap
   brew install sai
   
   # Windows
   scoop bucket add extras https://github.com/ArenaX-Labs/scoop-bucket.git
   scoop install sai
   ```

2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Install the project in editable mode (optional):
   ```bash
   pip install -e .
   ```

### Conda setup (optional but recommended)

Use Conda for an isolated environment:

```bash
# Create or update the env from environment.yml
conda env create -f environment.yml  # first time
# or
conda env update -f environment.yml --prune

# Activate
conda activate franka-golf-rl

# Install project in editable mode
pip install -e .

# Quick test
python src/test_env.py
```

Alternatively, use the helper script (non-interactive):
```bash
bash install_conda.sh            # uses default env name and python
bash install_conda.sh myenv 3.10 # custom env
```

## Usage

### Basic Environment Creation
```python
from sai_rl import SAIClient

# Create SAI client
sai = SAIClient(comp_id="franka-ml-hiring")
env = sai.make_env()

# Or use gymnasium directly
import gymnasium as gym
env = gym.make("FrankaIkGolfCourseEnv-v0", render_mode="human")
```

### Makefile helpers
```bash
make setup         # pip install deps + editable install
make setup-conda   # conda env create/update + editable install
make test          # run env smoke test
make train         # train SAC agent
make demo          # run demo (uses trained model if present)
make clean         # remove artifacts
```

### Training an Agent
```python
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv

# Wrap environment
env = DummyVecEnv([lambda: env])

# Create and train agent
model = SAC("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=1000000)
```

## Episode Termination

An episode ends when:
- Ball enters the hole (success)
- Club is dropped below 0.25m height
- Ball overshoots the hole by >0.1m
- Maximum time limit (650 steps) is reached

## Evaluation

The environment provides an evaluation function that tracks:
- Timestep when club was grasped
- Timestep when ball was hit
- Closest distance to club grip
- Final reward based on task completion

## Project Structure

```
franka_golf_rl/
├── requirements.txt          # Python dependencies
├── environment.yml           # Conda environment
├── install.sh                # Interactive installer
├── install_conda.sh          # Non-interactive conda setup
├── Makefile                  # Common tasks
├── README.md                 # This file
├── src/                      # Source code
│   ├── agents/               # RL agent implementations
│   ├── environments/         # Environment wrappers
│   ├── training/             # Training scripts
│   ├── demo.py               # Demo runner
│   ├── test_env.py           # Smoke test
│   └── train_agent.py        # Training script
├── notebooks/                # Jupyter/experiments
│   └── experiment_script.py
└── results/                  # Training results and models (gitignored)
```

## References

- [SAI Documentation](https://docs.competesai.com/getting-started/installation)
- [Franka Golf Environment](https://docs.competesai.com/environments/franka-golf)
