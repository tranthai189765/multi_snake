from ppo import PPO
import time
import os
import matplotlib.pyplot as plt
import gym
import marlenv
from marlenv.wrappers import make_snake

env, _, _, _= make_snake(num_envs=1, num_snakes=3)

algo = PPO(env=env,lr=1.0e-4, gamma=0.99, lam=0.95, clip=0.2, ent_coef=0.005, vf_coef=0.35, log_dir='runs/ppo_1_new_agent_reward_ver4')
algo.load(r"/workspace/multi_snake_game/snake_shared_policy_3_snakes_new_reward_ver3.pt")

algo.train(total_timesteps=5000000, steps=2048, update_epochs=4, batch_sz=256)
algo.save("snake_shared_policy_3_snakes_new_reward_ver4.pt")


# env, _, _, _= make_snake(num_envs=1, num_snakes=3, height=40,width=40)

# algo = PPO(env=env,lr=3e-4, gamma=0.99, lam=0.95, clip=0.2, ent_coef=0.015, vf_coef=0.35, log_dir='runs/ppo_40x40')
# algo.load(r"/workspace/multi_snake_game/runs/ppo_40x40/20260104-184928/ckpt_update_30000.pt")

# algo.train(total_timesteps=5000000, steps=256, update_epochs=4, batch_sz=64)
# algo.save("snake_shared_policy_ppo_40x40.pt")
