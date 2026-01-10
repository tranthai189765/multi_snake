import time
import os
import sys
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import torch
import marlenv
from marlenv.marlenv.wrappers import make_snake, RenderGUI
from algorithm.ppo import PPO

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# =======================
# Environment & model
# =======================
REWARD_DICT = {
    'fruit': +1.0,
    'kill': 0.0,
    'lose': 0.0,
    'win': 0.0,
    'time': 0.0,
}

NUM_EPISODES = 1
NUM_SNAKES = 4

env, _, _, _ = make_snake(
    num_envs=1,
    num_snakes=NUM_SNAKES,
    height=20,
    width=20,
    snake_length=3,
    vision_range=None,
    reward_dict=REWARD_DICT
)

ppo = PPO(env)

env = RenderGUI(env,
save_video=True,
video_path="ppo.mp4",
fps=10)

arr = ["PPO"] * 4
ppo.load(r"../snake_shared_policy_3_snakes_new_reward_ver3.pt")

# =======================
# Statistics (per snake)
# =======================
total_reward_per_snake = np.zeros(NUM_SNAKES)
total_lifetime_per_snake = np.zeros(NUM_SNAKES)

# =======================
# Render (episode 0 only)
# =======================

im = None

for ep in range(NUM_EPISODES):
    obs = env.reset()

    done = False
    alive = np.ones(NUM_SNAKES, dtype=bool)

    ep_reward = np.zeros(NUM_SNAKES)
    ep_lifetime = np.zeros(NUM_SNAKES)

    while not done:
        obs_t = torch.tensor(obs, dtype=torch.float32).to(device)

        with torch.no_grad():
            action, _, _, _ = ppo.model.get_action_and_value(obs_t)

        obs, reward, dones, info = env.step(action.cpu().numpy())

        reward = np.asarray(reward).reshape(-1)
        dones = np.asarray(dones).reshape(-1)

        ep_reward += reward

        # lifetime: mỗi step còn sống thì +1
        ep_lifetime += alive.astype(np.float32)
        alive &= ~dones

        done = alive.sum() == 0
        env.render(agent_names=arr)

    total_reward_per_snake += ep_reward
    total_lifetime_per_snake += ep_lifetime

    print(
        f"Episode {ep+1:02d} | "
        f"Mean reward/snake (ep): {ep_reward.mean():.3f} | "
        f"Mean lifetime/snake (ep): {ep_lifetime.mean():.1f}"
    )


env.close()

# =======================
# FINAL METRICS
# =======================
mean_reward_per_snake = (total_reward_per_snake / NUM_EPISODES).mean()
mean_lifetime_per_snake = (total_lifetime_per_snake / NUM_EPISODES).mean()

print("\n===== FINAL RESULT =====")
print(f"Mean reward per snake: {mean_reward_per_snake:.4f}")
print(f"Mean lifetime per snake (steps): {mean_lifetime_per_snake:.2f}")
