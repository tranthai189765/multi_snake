# test_env.py
"""
Test môi trường MARL-Snake bằng hành động ngẫu nhiên (Random Policy)

Mục đích:
- Kiểm tra môi trường có chạy ổn định không
- Kiểm tra reset / step / render
- Kiểm tra ghi video
"""

import random
import numpy as np
import gym
import marlenv
from marlenv.marlenv.wrappers import make_snake, RenderGUI


# =========================
# CẤU HÌNH HÀM THƯỞNG
# =========================
REWARD_DICT = {
    'fruit': 1.0,
    'kill': 0.0,
    'lose': 0.0,
    'win': 0.0,
    'time': 0.0,
}


def test_random_policy(
    num_episodes=1,
    max_steps=1000,
    render=True
):
    """
    Chạy môi trường với hành động ngẫu nhiên cho tất cả tác tử
    """

    NUM_SNAKES = 4
    HEIGHT = 20
    WIDTH = 20
    SNAKE_LENGTH = 3

    # =========================
    # KHỞI TẠO MÔI TRƯỜNG
    # =========================
    env, obs_shape, action_shape, properties = make_snake(
        num_envs=1,
        height=HEIGHT,
        width=WIDTH,
        num_snakes=NUM_SNAKES,
        snake_length=SNAKE_LENGTH,
        vision_range=5,
        frame_stack=1,
        reward_dict=REWARD_DICT,
        render_mode=render
    )

    # Wrapper render + ghi video
    if render:
        env = RenderGUI(
            env,
            save_video=True,
            video_path="random_policy_test.mp4",
            fps=15
        )

    print("=== TEST RANDOM POLICY ===")
    print(f"Observation shape : {obs_shape}")
    print(f"Action shape      : {action_shape}")
    print(f"Num snakes        : {properties['num_snakes']}")
    print("=" * 40)

    # =========================
    # CHẠY EPISODES
    # =========================
    for ep in range(num_episodes):
        obs = env.reset()
        if isinstance(obs, tuple):
            obs = obs[0]

        dones = [False] * NUM_SNAKES
        ep_rewards = np.zeros(NUM_SNAKES)

        step = 0
        while not all(dones) and step < max_steps:
            if render:
                env.render(agent_names=["Random"] * NUM_SNAKES)

            # Random action cho mỗi tác tử
            actions = []
            for i in range(NUM_SNAKES):
                if not dones[i]:
                    action = random.randint(0, action_shape - 1)
                    actions.append(action)
                else:
                    actions.append(0)

            obs, rewards, next_dones, info = env.step(actions)

            for i in range(NUM_SNAKES):
                if not dones[i]:
                    ep_rewards[i] += rewards[i]
                    if next_dones[i]:
                        dones[i] = True

            step += 1

        print(
            f"Episode {ep + 1:02d} | "
            f"Avg Reward = {np.mean(ep_rewards):6.2f} | "
            f"Steps = {step}"
        )

    env.close()
    print("=== DONE ===")


if __name__ == "__main__":
    # Test nhanh 1 episode + render
    test_random_policy(num_episodes=1, render=True)

    # Hoặc test nhiều episode không render
    # test_random_policy(num_episodes=20, render=False)
