from src.custom_dmcontrol_env.dmcontrol_env import make_env as DMMakeEnv
from src.custom_minigrid_env.minigrid_env import make_env as MGMakeEnv
from src.custom_metaworld_env.metaworld_env import make_env as MWMakeEnv


def make_env(cfg):
    if cfg.env == 'dmcontrol':
        return DMMakeEnv(cfg)
    elif cfg.env == 'minigrid':
        return MGMakeEnv(cfg)
    elif cfg.env == 'metaworld':
        return MWMakeEnv(cfg)
    else:
        raise ValueError(f'Unknown env: {cfg.env}')
