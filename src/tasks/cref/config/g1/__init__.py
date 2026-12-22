"""Register independent CReF training and play tasks."""

from mjlab.tasks.registry import register_mjlab_task

from src.tasks.cref.rl import CReFOnPolicyRunner
from src.tasks.cref.env_cfg import unitree_g1_cref_env_cfg, unitree_g1_ssr_v2_env_cfg
from ...sensors.depth_noise import DepthNoiseCfg
from .rl_cfg import unitree_g1_cref_ppo_runner_cfg

for task_id, play in (("Unitree-G1-SSR", False), ("Unitree-G1-SSR-Play", True)):
    register_mjlab_task(
        task_id=task_id,
        env_cfg=unitree_g1_cref_env_cfg(play=play),
        play_env_cfg=unitree_g1_cref_env_cfg(play=True),
        rl_cfg=unitree_g1_cref_ppo_runner_cfg(),
        runner_cls=CReFOnPolicyRunner,
    )

v2 = unitree_g1_cref_ppo_runner_cfg()
v2.experiment_name = "g1_ssr_v2"
# Style is added per policy step. At 50 Hz, 0.04 per step is 2 per second.
v2.amp_reward_coef = 0.04
v2.support_reward_coef = 2.0
register_mjlab_task(
    task_id="Unitree-G1-SSR-V2",
    env_cfg=unitree_g1_ssr_v2_env_cfg(),
    play_env_cfg=unitree_g1_ssr_v2_env_cfg(play=True),
    rl_cfg=v2,
    runner_cls=CReFOnPolicyRunner,
)

for suffix, pure, noisy in (("PureTerrain", True, False), ("DepthNoise", False, True),
                            ("PureTerrain-DepthNoise", True, True)):
    register_mjlab_task(
        task_id=f"Unitree-G1-SSR-V2-{suffix}",
        env_cfg=unitree_g1_ssr_v2_env_cfg(
            pure_terrain_scan=pure, noise=DepthNoiseCfg(curriculum=True) if noisy else None),
        play_env_cfg=unitree_g1_ssr_v2_env_cfg(play=True, pure_terrain_scan=pure),
        rl_cfg=v2,
        runner_cls=CReFOnPolicyRunner,
    )
