from __future__ import annotations

import importlib
import os
import sys

import yaml

SHIFTED_TABLE_TASKS = {"dump_bin_bigbin", "put_bottles_dustbin"}


def enter_robotwin() -> None:

    root = os.environ["ROBOTWIN_ROOT"]
    os.chdir(root)
    for path in (root, os.path.join(root, "description", "utils")):
        if path not in sys.path:
            sys.path.insert(0, path)


def task_args(task_name: str, setting: str, texture_split: str) -> dict:

    from envs import CONFIGS_PATH

    def load(path: str) -> dict:
        with open(path, encoding="utf-8") as stream:
            return yaml.safe_load(stream)

    args = load(f"./task_config/{setting}.yml")
    embodiments = load(os.path.join(CONFIGS_PATH, "_embodiment_config.yml"))
    cameras = load(os.path.join(CONFIGS_PATH, "_camera_config.yml"))
    assert args["embodiment"] == ["aloha-agilex"], args["embodiment"]
    robot_file = embodiments["aloha-agilex"]["file_path"]
    robot = load(os.path.join(robot_file, "config.yml"))
    head = cameras[args["camera"]["head_camera_type"]]
    args.update(
        task_name=task_name, task_config=setting, ckpt_setting=None, head_camera_h=head["h"], head_camera_w=head["w"],
        left_robot_file=robot_file, right_robot_file=robot_file, dual_arm_embodied=True,
        left_embodiment_config=robot, right_embodiment_config=robot, eval_mode=True, eval_video_log=False,
        texture_split=texture_split, policy_name="loopengine",
    )
    return args


def make_env(task_name: str):
    return getattr(importlib.import_module(f"envs.{task_name}"), task_name)()


def setup_scene(env, args: dict, seed: int, episode_index: int) -> None:

    name = type(env).__name__
    _, xlim, ylim, _ = type(env).get_cluttered_table.__defaults__
    shift = 0.9 if name in SHIFTED_TABLE_TASKS else 0.0
    xlim[:], ylim[:] = [-0.59 + shift, 0.59 + shift], [-0.34, 0.34]
    env.setup_demo(now_ep_num=episode_index, seed=seed, is_test=True, **args)
    assert (env.table_xy_bias[0] != 0) == (name in SHIFTED_TABLE_TASKS), (name, env.table_xy_bias)
    if env.random_background:
        for texture in (env.wall_texture, env.table_texture):
            assert texture is None or texture.startswith(args["texture_split"] + "/"), (texture, args["texture_split"])


def set_check_state(env) -> None:

    from envs.utils import ArmTag, get_face_prod

    name = type(env).__name__
    if name == "open_laptop":
        env.arm_tag = ArmTag("left" if get_face_prod(env.laptop.get_pose().q, [1, 0, 0], [1, 0, 0]) > 0 else "right")
    elif name in ("place_object_scale", "put_object_cabinet"):
        env.arm_tag = ArmTag("right" if env.object.get_pose().p[0] > 0 else "left")
        if name == "put_object_cabinet":
            env.origin_z = env.object.get_pose().p[2]


def expert_check(env, args: dict, seed: int) -> tuple[str, dict | None]:

    from envs.utils.create_actor import UnStableError

    try:
        setup_scene(env, args, seed, 0)
        info = env.play_once()
        accepted = bool(env.plan_success and env.check_success())
        env.close_env()
    except UnStableError:
        env.close_env()
        return "unstable", None
    except Exception as exc:
        env.close_env()
        return f"error:{type(exc).__name__}:{str(exc)[:160]}", None
    return ("accepted", info["info"]) if accepted else ("expert_fail", None)


def episode_instructions(task_name: str, info: dict, seed: int) -> dict:

    import random

    import numpy as np
    from generate_episode_instructions import generate_episode_descriptions

    random.seed(seed)
    descriptions = generate_episode_descriptions(task_name, [info], 100)[0]
    rng = np.random.default_rng(seed)
    return {split: str(descriptions[split][rng.integers(len(descriptions[split]))]) for split in ("seen", "unseen")}
