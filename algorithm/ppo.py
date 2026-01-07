import torch
import torch.nn as nn
from torch.distributions import Categorical
import torch.optim as optim
import numpy as np
from collections import deque
from algorithm.agent import Agent
import time
import os
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class PPO:
    def __init__(self, env, model=None, lr=1.5e-4, gamma=0.99, lam=0.95, clip=0.2, ent_coef=0.01, vf_coef=0.35, log_dir='runs/ppo_3_new_reward'):
        """
            Khoi tao doi tuong, trong do:
            env : moi truong snake.
            model: model su dung (Agent())
        """
        self.env = env
        if model is None:
            self.model = Agent(env).to(device)
        else:
            self.model = model.to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.gamma = gamma
        self.lam = lam
        self.clip = clip
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        if len(env.observation_space.shape) == 3:
            # Nếu shape là (H, W, C) -> Single Agent
            self.n_agents = 1
        else:
            # Nếu shape là (N, H, W, C) -> Multi Agent
            self.n_agents = env.observation_space.shape[0]
        self.lr = lr
        
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        self.log_dir = os.path.join(log_dir, timestamp)
        os.makedirs(self.log_dir, exist_ok=True)
        self.writer = SummaryWriter(self.log_dir)
        self.global_step = 0 
        self.epoch = 0


    # Tinh GAE     
    def compute_gae(self, rewards, values, dones):
        adv = torch.zeros_like(rewards)
        last_adv = 0
        for t in reversed(range(len(rewards))):
            mask = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * values[t+1] * mask - values[t]
            last_adv = delta + self.gamma * self.lam * mask * last_adv
            adv[t] = last_adv
        return adv
    

    def PPO_update(self, obs, actions, logprob_old, returns, advantages, odd_values,
                   epochs=4, batch_sz=32, is_norm_adv=True, clip_vloss=True):
        """_summary_

        Args:
            obs: obversation, (T*N_agents, H, W, C)
            actions: hanh dong, (T*N_agents, )
            logprob_old: xac suat cua hanh dong chon (T*N_agents, )
            returns: (T*N_agents)
            advantages: GAE, (T*N_agents, )
            odd_values: gia tri value cu (T*N_agents, )
            
        """
        # Dua vao tensor
        obs = torch.tensor(obs, dtype=torch.float32, device=device)
        actions = torch.tensor(actions, device=device)
        logprob_old = torch.tensor(logprob_old, device=device)
        returns = torch.tensor(returns, device=device)
        advantages = torch.tensor(advantages, device=device)
        odd_values = torch.tensor(odd_values, device=device)
        n = len(obs)
        
        # Luu
        total_actor_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        total_approx_kl = 0.0
        num_updates = 0
        
        # Vong lap
        for _ in range(epochs):
            perm = torch.randperm(n, device=device)
            # idxs = np.arange(n)
            for start in range(0, n, batch_sz):
                end = start + batch_sz
                batch_idx = perm[start:end]
                batch_obs = obs[batch_idx]
                batch_actions = actions[batch_idx]
                batch_oldlog = logprob_old[batch_idx]
                batch_returns = returns[batch_idx]
                batch_advantages = advantages[batch_idx]
                batch_odd_values = odd_values[batch_idx]
                
                _, logprob, entropy, value = self.model.get_action_and_value(batch_obs, batch_actions)
                
                # Tinh ratio
                ratio = (logprob - batch_oldlog).exp()
                
                if is_norm_adv:
                    batch_advantages = (batch_advantages - batch_advantages.mean())/(batch_advantages.std() + 1e-8)
                
                # Loss cua Policy actor
                surr1 = -ratio * batch_advantages
                surr2 = -torch.clamp(ratio, 1-self.clip, 1+self.clip) * batch_advantages
                actor_loss = torch.max(surr1, surr2).mean()
                
                # Loss cua Value critic
                value = value.view(-1)
                if clip_vloss:
                    v_loss_unclipped = (value - batch_returns)**2
                    v_clipped = batch_odd_values + torch.clamp(value - batch_odd_values, -self.clip, self.clip)
                    v_loss_clipped = (v_clipped - batch_returns)**2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5*((value - batch_returns)**2).mean()
                
                # Entropy loss
                entropy_loss = entropy.mean()
                
                # loss = tong cac loss
                loss = actor_loss - self.ent_coef*entropy_loss + self.vf_coef*v_loss
                
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                self.optimizer.step()
                
                with torch.no_grad():
                    approx_kl = (batch_oldlog - logprob).mean().item()
                    total_actor_loss += actor_loss.item()
                    total_value_loss += v_loss.item()
                    total_entropy += entropy_loss.item()
                    total_approx_kl += approx_kl
                    num_updates += 1
                    self.global_step += 1

        # Metrics
        if num_updates == 0:
            return {}
        metrics = {
            'actor_loss': total_actor_loss / num_updates,
            'value_loss': total_value_loss / num_updates,
            'entropy': total_entropy / num_updates,
            'approx_kl': total_approx_kl / num_updates
        }
        return metrics
            
        
    # Rollout trajectory
    def rollout(self, steps):
        """_summary_

        Args:
            steps (int): rollout step cho 1 env.
        Nhan dau vao obs : (n_agents, w, h, c) 
        """
        obs = np.array(self.env.reset())
        
        if self.n_agents == 1 and obs.ndim == 3:
            # print("vao day")
            obs = obs[np.newaxis, ...] # Thêm 1 chiều vào đầu: (1, H, W, C)
            
        T = steps
        N_agents = self.n_agents

        # Buffer
        locals_obs_buf = []
        actions_buf = []
        logp_buf = []
        rewards_buf = []
        dones_buf = []
        values_buf = []

        # Luu
        episode_rewards = []
        ep_ret_acc = np.zeros(N_agents, dtype=np.float32)

        for _ in range(0, steps):
            locals_obs = torch.tensor(obs, dtype=torch.float32, device=device)
            with torch.no_grad():
                # action_t, logprob_t, entropy_t, value_t co shape (N_agents, )
                actions_t, logprob_t, entropy_t, value_t = self.model.get_action_and_value(locals_obs)
                action_np = actions_t.cpu().numpy()
                logp_np = logprob_t.cpu().numpy()
                
                # value_np = value_t.cpu().numpy().squeeze()
                # Moi
                value_np = value_t.cpu().numpy().reshape(self.n_agents)
                
                
            # Next step
            next_obs, reward, dones, info = self.env.step(action_np)
            
            # them neu la 1 agent
            if self.n_agents == 1:
                # Nếu 1 agent, wrap lại thành list/array để code phía dưới chạy đúng
                # print("vao day lan nua")
                if np.isscalar(reward): reward = [reward]
                if np.isscalar(dones): dones = [dones]
                
            reward_arr = np.array(reward).reshape(N_agents,)
            done_arr = np.array(dones).astype(float).reshape(N_agents,)
            
            # Luu lai
            ep_ret_acc += reward_arr
            for i in range(N_agents):
                if done_arr[i]:
                    episode_rewards.append(ep_ret_acc[i])
                    ep_ret_acc[i] = 0.0

            locals_obs_buf.append(obs.copy()) #(T, N, H, W, C)
            actions_buf.append(action_np)
            logp_buf.append(logp_np)
            dones_buf.append(done_arr)
            rewards_buf.append(reward_arr)
            values_buf.append(value_np)

            # Next obs
            obs = np.array(next_obs)
            if np.all(done_arr):
                obs = np.array(self.env.reset())
            
            # Them cai nay    
            if self.n_agents == 1 and obs.ndim == 3:
            # print("vao day")
                obs = obs[np.newaxis, ...]

        # Lay bootstrap T+1
        final_obs = torch.tensor(obs, dtype=torch.float32, device=device)
        with torch.no_grad():
            _, _, _, v_last_t = self.model.get_action_and_value(final_obs)
            # v_last = v_last_t.cpu().numpy().squeeze()  # (N,)
            # Moi
            v_last = v_last_t.cpu().numpy().reshape(self.n_agents)
        
        # Noi lai voi nhau
        local_obs_arr = np.stack(locals_obs_buf, axis=0) #(T, N, H, W, C)
        actions_arr = np.stack(actions_buf, axis=0)
        logp_arr = np.stack(logp_buf, axis=0)
        rewards_arr = np.stack(rewards_buf, axis=0)
        dones_arr = np.stack(dones_buf, axis=0)
        values_arr = np.stack(values_buf, axis=0)
        values_boot = np.concatenate([values_arr, v_last[None, :]], axis=0)

        # Chuyen sang torch de cho vao tinh GAE
        rewards_t = torch.tensor(rewards_arr, dtype=torch.float32, device=device)
        dones_t = torch.tensor(dones_arr, dtype=torch.float32, device=device)
        values_t = torch.tensor(values_boot, dtype=torch.float32, device=device)

        # Tinh GAE (shape = (T, N_agents))
        advantages_t = self.compute_gae(rewards_t, values_t, dones_t)
        returns_t = advantages_t + values_t[:-1]

        #Flatten thanh shape (T*N_agent, ...)
        T_actual = advantages_t.shape[0]
        obs_flat = local_obs_arr.reshape(T_actual * N_agents, *local_obs_arr.shape[2:])  # (T*N, H, W, C)
        actions_flat = actions_arr.reshape(-1)   # (T*N,)
        logp_flat = logp_arr.reshape(-1)         # (T*N,)
        adv_flat = advantages_t.reshape(-1).cpu().numpy()
        returns_flat = returns_t.reshape(-1).cpu().numpy()
        old_values_flat = values_arr.reshape(-1)  # (T*N,)
        # So lieu thong ke
        stats = {
            'mean_reward_per_step_per_agent': rewards_arr.mean(),
            'mean_episode_return': np.mean(episode_rewards) if len(episode_rewards) > 0 else float(np.nan),
            'episodes_collected': len(episode_rewards),
            'max_reward_in_rollout' : rewards_arr.max()
        }

        return obs_flat, actions_flat, logp_flat, returns_flat, adv_flat, old_values_flat, stats
    
    def train(self, total_timesteps, steps=256, update_epochs=4, batch_sz=64):
        """
        Args:
            total_timesteps (int): Tổng số bước môi trường muốn train (Ví dụ: 1_000_000)
            steps (int): Số bước rollout mỗi vòng lặp (Buffer size). Nên để 2048.
        """
        # Tính toán số lượng vòng lặp update cần thiết
        # Nếu dùng VecEnv thì thực tế số bước là steps * num_envs. 
        # Ở đây giả sử steps là tổng buffer size.
        num_updates = total_timesteps // steps
        
        print(f"Start training for {total_timesteps} timesteps ({num_updates} updates)...")
        
        start_time = time.time()
        
        for update in tqdm(range(1, num_updates + 1)):
            self.epoch = update
            
            # --- 1. LEARNING RATE DECAY (QUAN TRỌNG) ---
            # Tính toán tỷ lệ thời gian còn lại (từ 1.0 giảm về 0)
            frac = 1.0 - (update - 1.0) / num_updates
            
            # Lấy learning rate ban đầu từ optimizer (hoặc self.lr nếu bạn lưu nó)
            # Giả sử lr ban đầu là 2.5e-4
            current_lr = self.lr 
            
            # Cập nhật LR vào optimizer
            self.optimizer.param_groups[0]["lr"] = current_lr
            # -------------------------------------------

            # 2. Rollout
            obs, actions, logp_old, returns, adv, old_values, stats = self.rollout(steps)
            
            # 3. Update PPO
            metrics = self.PPO_update(obs, actions, logp_old, returns, adv, old_values, update_epochs, batch_sz)
            
            # 4. Logging & Print
            # Tính FPS (Frame Per Second) để xem tốc độ train
            global_step = update * steps
            fps = int(global_step / (time.time() - start_time))

            print(f"[Update {update}/{num_updates}] Step: {global_step}  FPS: {fps}  "
                  f"Mean Reward: {stats['mean_reward_per_step_per_agent']:.4f}  "
                  f"Ep Return: {stats['mean_episode_return']:.2f}  LR: {current_lr:.6f}")
            
            if metrics:
                self.writer.add_scalar('loss/actor', metrics['actor_loss'], global_step)
                self.writer.add_scalar('loss/value', metrics['value_loss'], global_step)
                self.writer.add_scalar('policy/entropy', metrics['entropy'], global_step)
                self.writer.add_scalar('policy/learning_rate', current_lr, global_step) # Log LR
                
            self.writer.add_scalar('env/mean_episode_return', stats['mean_episode_return'], global_step)
            self.writer.add_scalar('env/episodes_collected', stats['episodes_collected'], global_step)

            if update % 5 == 0:
                self.writer.flush()

            # Save Best Model
            if not np.isnan(stats['mean_episode_return']):
                if not hasattr(self, 'best_return'):
                    self.best_return = -float('inf')
                if stats['mean_episode_return'] > self.best_return:
                    self.best_return = stats['mean_episode_return']
                    print(f"--> New Best Model: {self.best_return:.2f}")
                    self.save(os.path.join(self.log_dir, "best_model.pt"))

            # Save Checkpoint periodically
            if update % 10000 == 0:
                self.save(os.path.join(self.log_dir, f"ckpt_update_{update}.pt"))
            
        self.writer.close()
        print("Training Finished!")

            
    def save(self, path):
        """
        Luu model
        """
        torch.save({
        'model_state_dict': self.model.state_dict(),
        'optimizer_state_dict': self.optimizer.state_dict(),
        'epoch': self.epoch,
        }, path)
        
    def load(self, path):
        """
        Tai lai model
        """
        checkpoint = torch.load(path, map_location=device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epoch = checkpoint.get('epoch', 0)
    
    
        