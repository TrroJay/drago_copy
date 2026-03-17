"""
MetaWorld environment wrapper for DRAGO.
Adapted from tdmpc2/envs/metaworld.py to be compatible with DRAGO's interface.
"""

import numpy as np
import gymnasium as gym
from collections import defaultdict

try:
    from metaworld.env_dict import ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE
except ImportError:
    raise ImportError(
        "Please install metaworld: "
        "pip install git+https://github.com/Farama-Foundation/Metaworld.git"
    )


class MetaWorldWrapper(gym.Wrapper):
    """
    MetaWorld wrapper compatible with DRAGO.
    Adapts from tdmpc2/envs/metaworld.py
    
    Key features:
    - Uses gymnasium API (5 return values from step)
    - Supports configurable action_repeat
    - Matches TDMPC2's MetaWorld environment behavior
    """
    
    def __init__(self, env, cfg):
        super().__init__(env)
        self.env = env
        self.cfg = cfg
        
        # MetaWorld specific camera configuration (same as TDMPC2)
        self.camera_name = "corner2"
        self.env.model.cam_pos[2] = [0.75, 0.075, 0.7]
        self.env._freeze_rand_vec = False
        self.seed = cfg.seed
        
        # Configurable action repeat (default 2 to match TDMPC2)
        self._action_repeat = getattr(cfg, 'action_repeat', 2)

    def reset(self, **kwargs):
        """Reset environment and return initial observation."""
        obs, info = self.env.reset(**kwargs)
        obs = obs.astype(np.float32)
        
        # MetaWorld specific: perform a zero action step
        # This is required for proper initialization in MetaWorld
        self.env.step(np.zeros(self.env.action_space.shape))
        
        return obs

    def step(self, action):
        """
        Execute action with action repeat.
        
        Returns:
            obs: observation (np.float32)
            reward: accumulated reward
            terminated: whether episode terminated
            truncated: whether episode truncated
            info: additional info (as defaultdict)
        """
        import torch
        # Convert action to numpy if it's a tensor
        if isinstance(action, torch.Tensor):
            action = action.cpu().numpy()
        
        reward = 0.0
        terminated = False
        truncated = False
        info = {}
        
        # Action repeat (same as TDMPC2's hardcoded 2 steps)
        for _ in range(self._action_repeat):
            obs, r, term, trunc, inf = self.env.step(action.copy())
            reward += r
            terminated = terminated or term
            truncated = truncated or trunc
            info.update(inf)
            
        obs = obs.astype(np.float32)
        return obs, reward, terminated, truncated, defaultdict(float, info)

    @property
    def unwrapped(self):
        return self.env.unwrapped

    def render(self, mode='rgb_array', width=384, height=384, camera_id=None):
        """Render the environment."""
        return self.env.render().copy()


def make_env(cfg):
    """
    Make MetaWorld environment for DRAGO experiments.
    
    Matches TDMPC2's MetaWorld environment behavior:
    - Uses ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE
    - Task format: "mw-<task_name>-v2" -> "<task_name>-v3-goal-observable"
    - Supports only state observations
    - Action repeat of 2 (configurable via cfg.action_repeat)
    - Episode length of 100 steps before truncation
    
    Args:
        cfg: Configuration object with attributes:
            - task: task name (e.g., "mw-drawer-close-v2")
            - seed: random seed
            - obs: observation type (must be "state")
            - action_repeat: number of times to repeat each action
    
    Returns:
        Wrapped MetaWorld environment compatible with DRAGO
    """
    # Parse task name
    # Input: "mw-drawer-close-v2" -> Output: "drawer-close-v3-goal-observable"
    task_suffix = cfg.task.split("-", 1)[-1]  # Remove "mw-" prefix
    env_id = task_suffix.replace("-v2", "-v3") + "-goal-observable"
    
    if env_id not in ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE:
        raise ValueError(f'Unknown task: {cfg.task} (converted to {env_id})')
    
    # Check observation type
    obs_type = getattr(cfg, 'obs', 'state')
    assert obs_type == 'state', f"MetaWorld only supports state observations, got {obs_type}"
    
    # Create the base environment
    env = ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE[env_id](
        seed=cfg.seed,
        render_mode="rgb_array"
    )
    
    # Apply MetaWorld wrapper
    env = MetaWorldWrapper(env, cfg)
    
    # Set random seeds
    env.action_space.seed(cfg.seed)
    if hasattr(env.observation_space, 'seed'):
        env.observation_space.seed(cfg.seed)
    
    # Set convenience attributes for DRAGO (same as dmcontrol_env.py)
    cfg.obs_shape = tuple(int(x) for x in env.observation_space.shape)
    cfg.action_shape = tuple(int(x) for x in env.action_space.shape)
    cfg.action_dim = env.action_space.shape[0]
    
    return env
