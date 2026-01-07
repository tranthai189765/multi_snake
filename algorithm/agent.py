import numpy as np
import torch.nn as nn
import gym
import torch
from torch.distributions.categorical import Categorical
# Khoi tao trong so mang
def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    
    return layer


class Agent(nn.Module):
    def __init__(self, env):
        super().__init__()
        print(env.observation_space.shape)
        # print(env.action_space.n)
        if len(env.observation_space.shape) == 3:
            channel, h, w = env.observation_space.shape[2], env.observation_space.shape[0], env.observation_space.shape[1]
        else:
            channel, h, w = env.observation_space.shape[3], env.observation_space.shape[1], env.observation_space.shape[2]
        num_action = env.action_space.n
        # CNN feature
        self.CNN_feature = nn.Sequential(
            layer_init(nn.Conv2d(channel, 32, kernel_size=3, stride=1, padding=1)),
            nn.ReLU(),
            # nn.MaxPool2d(kernel_size=2, stride=2), #(32, 10, 10)
            # layer_init(nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1)),
            layer_init(nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)),
            nn.ReLU(),
            # nn.MaxPool2d(kernel_size=2, stride=2), #(64, 5, 5)
            nn.Flatten()
        )
        
        with torch.no_grad():
            dummy = torch.zeros(1, channel, h, w)
            n_flat = self.CNN_feature(dummy).shape[1]
            
        # Actor
        self.actor = nn.Sequential(
            layer_init(nn.Linear(n_flat, 512)),
            nn.ReLU(),
            
            layer_init(nn.Linear(512, num_action), std=0.01)
        )
        
        #Critic
        self.critic = nn.Sequential(
            layer_init(nn.Linear(n_flat, 512)),
            nn.ReLU(),
            layer_init(nn.Linear(512, 1), std=1.0)
        )
        
    # Ham preprocess
    def _process_obs(self, x):
        # 1. Permute: (B, H, W, C) -> (B, C, H, W)
        # 2. Normalize: chia cho 255
        if x.max() > 1.0:
            x = x / 255.0
        return x
    
    # Forward cua critic
    def get_value(self, x):
        # x = x.clone()
        x = self._process_obs(x)
        
        if x.ndim == 3:
            return self.critic(self.CNN_feature(x.permute(2, 0, 1).unsqueeze(0)))
        
        return self.critic(self.CNN_feature(x.permute(0, 3, 1, 2)))
    
    # Forward cua actor va ca critic
    def get_action_and_value(self, x, action=None):
        # x = x.clone()
        x = self._process_obs(x)
        
        if x.ndim == 3:
            hidden = self.CNN_feature(x.permute(2, 0, 1).unsqueeze(0))
        else:
            hidden = self.CNN_feature(x.permute(0, 3, 1, 2))
        logits = self.actor(hidden)
        probs = Categorical(logits=logits)
        
        if action is None:
            action = probs.sample()

        if x.ndim == 3:
             return action.squeeze(0), probs.log_prob(action).squeeze(0), probs.entropy().squeeze(0), self.critic(hidden).squeeze(0)

        return action, probs.log_prob(action), probs.entropy(), self.critic(hidden)
    
    
        
    
    
    
    

