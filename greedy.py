import numpy as np
import time
import random
from marlenv.marlenv.wrappers import make_snake, RenderGUI

REWARD_DICT = {
    'fruit': 1.0,     # Rất cao: Khuyến khích ăn mồi tối đa
    'kill': 0.0,      # Không thưởng: Không khuyến khích đánh nhau
    'lose': 0.0,     # Phạt nặng khi chết
    'win': 0.0,
    'time': 0.0,     # Phạt nhẹ: Để nó thong thả tìm mồi
}

class FruitSeekingAgent:
    def __init__(self, agent_id=0):
        self.agent_id = agent_id
        # Định nghĩa các kênh (Channel)
        self.CH_WALL = 0
        self.CH_FRUIT = 1
        self.CH_OTHER_HEAD = 2
        self.CH_OTHER_BODY = 3
        self.CH_OTHER_TAIL = 4
        self.CH_MY_HEAD = 5
        self.CH_MY_BODY = 6
        self.CH_MY_TAIL = 7
        
        # Những thứ đâm vào là chết ngay lập tức
        self.deadly_channels = [
            self.CH_WALL, 
            self.CH_OTHER_HEAD, 
            self.CH_OTHER_BODY, 
            self.CH_OTHER_TAIL, 
            self.CH_MY_BODY, 
            self.CH_MY_TAIL
        ]
        
        self.current_direction = None 

    def get_action(self, obs):
        """
        Chiến thuật cực đơn giản:
        1. Tìm quả táo gần nhất.
        2. Trong 3 nước đi (Thẳng, Trái, Phải), nước nào không chết ngay lập tức 
           và gần táo hơn thì đi.
        """
        head_pos = np.argwhere(obs[:, :, self.CH_MY_HEAD] == 1)
        if len(head_pos) == 0: return 0
        hy, hx = head_pos[0]

        # --- 1. XÁC ĐỊNH MỤC TIÊU (QUẢ TÁO) ---
        fruit_positions = np.argwhere(obs[:, :, self.CH_FRUIT] == 1)
        target_fruit = None
        
        # Tìm quả táo gần nhất theo khoảng cách Manhattan
        if len(fruit_positions) > 0:
            dists = [abs(hy - fy) + abs(hx - fx) for fy, fx in fruit_positions]
            target_fruit = fruit_positions[np.argmin(dists)]

        # --- 2. KHỞI TẠO HƯỚNG ---
        if self.current_direction is None:
            # Mặc định tìm hướng dựa trên thân
            curr_dir = (-1, 0)
            for dy_nb, dx_nb in [(-1,0),(1,0),(0,-1),(0,1)]:
                by, bx = hy + dy_nb, hx + dx_nb
                if 0 <= by < obs.shape[0] and 0 <= bx < obs.shape[1]:
                    if obs[by, bx, self.CH_MY_BODY] == 1 or obs[by, bx, self.CH_MY_TAIL] == 1:
                        curr_dir = (hy - by, hx - bx)
                        break
            self.current_direction = curr_dir

        dy, dx = self.current_direction
        possible_moves = {0: (dy, dx), 1: (-dx, dy), 2: (dx, -dy)}
        
        scores = []
        
        # --- 3. ĐÁNH GIÁ TỪNG NƯỚC ĐI ---
        for action in [0, 1, 2]:
            mdy, mdx = possible_moves[action]
            ny, nx = hy + mdy, hx + mdx
            
            # [A] KIỂM TRA SỐNG CÒN CƠ BẢN (Chạm là chết)
            # Nếu đi vào tường hoặc vật cản -> Score cực thấp (-infinity)
            if (ny < 0 or ny >= obs.shape[0] or nx < 0 or nx >= obs.shape[1]):
                scores.append(-float('inf'))
                continue

            is_dead = False
            for ch in self.deadly_channels:
                if obs[ny, nx, ch] == 1:
                    is_dead = True
                    break
            
            if is_dead:
                scores.append(-float('inf'))
                continue

            # [B] TÍNH ĐIỂM DỰA TRÊN KHOẢNG CÁCH TỚI TÁO (Duy nhất)
            score = 0
            if target_fruit is not None:
                # Khoảng cách Manhattan mới
                dist = abs(ny - target_fruit[0]) + abs(nx - target_fruit[1])
                # Càng gần táo điểm càng cao (negative distance)
                score = -dist 
            else:
                score = 0 # Không có táo thì đi bừa

            scores.append(score)

        # CHỌN HÀNH ĐỘNG
        # Nếu tất cả đều chết (-inf), chọn 0 để kết thúc đau khổ
        if all(s == -float('inf') for s in scores):
            chosen = 0
        else:
            # Chọn nước đi có điểm cao nhất
            max_s = max(scores)
            best_actions = [i for i, v in enumerate(scores) if v == max_s]
            chosen = random.choice(best_actions)

        self.current_direction = possible_moves[chosen]
        return chosen

def evaluate_agents(num_episodes=20, render=False):
    # Cấu hình môi trường
    NUM_SNAKES = 4
    HEIGHT = 20
    WIDTH = 20
    SNAKE_LENGTH = 5

    # Tạo môi trường gốc
    env, _, _, _ = make_snake(
        num_envs=1, 
        num_snakes=NUM_SNAKES, 
        height=HEIGHT, 
        width=WIDTH, 
        snake_length=SNAKE_LENGTH,
        reward_dict=REWARD_DICT # Đảm bảo biến này đã được định nghĩa trước đó
    )
    arr = ["Greedy"] * 4
    # Kiểm tra mode render
    if render:
        env = RenderGUI(env, save_video=True, video_path="greedy.mp4" ,fps=10) 

    # Khởi tạo Agents
    agents = [FruitSeekingAgent(agent_id=i) for i in range(NUM_SNAKES)]
    
    total_rewards = np.zeros(NUM_SNAKES)
    total_timesteps = np.zeros(NUM_SNAKES)

    print(f"--- BẮT ĐẦU EVALUATION TRÊN {num_episodes} EPISODES (Render={render}) ---")

    for ep in range(num_episodes):
        obs = env.reset()
        # Xử lý trường hợp reset trả về tuple (obs, info)
        if isinstance(obs, tuple):
            obs = obs[0]
            
        dones = [False] * NUM_SNAKES
        ep_rewards = np.zeros(NUM_SNAKES)
        ep_timesteps = np.zeros(NUM_SNAKES)
        step_count = 0
        
        while not all(dones):
            # Hiển thị giao diện nếu ở mode render
            if render:
                env.render(agent_names=arr)
                # time.sleep(0.01) # Mở ra nếu muốn xem chậm hơn

            actions = []
            for i in range(NUM_SNAKES):
                if not dones[i]:
                    ep_timesteps[i] += 1 
                    action = agents[i].get_action(obs[i])
                    actions.append(action)
                else:
                    actions.append(0) 
            
            obs, rewards, next_dones, info = env.step(actions)
            
            # Cập nhật trạng thái dones và rewards
            for i in range(NUM_SNAKES):
                if not dones[i]:
                    ep_rewards[i] += rewards[i]
                    if next_dones[i]:
                        dones[i] = True
            
            step_count += 1
            if step_count > 1000: 
                break
        
        total_rewards += ep_rewards
        total_timesteps += ep_timesteps
        
        print(f"Ep {ep+1:02d}: Avg Reward: {np.mean(ep_rewards):6.2f} | Avg Timelife: {np.mean(ep_timesteps):5.1f}")

    # --- TỔNG KẾT ---
    mean_rewards = total_rewards / num_episodes
    mean_timelife = total_timesteps / num_episodes

    print("\n" + "="*50)
    print(f"KẾT QUẢ CUỐI CÙNG ({num_episodes} Episodes)")
    print("-" * 50)
    for i in range(NUM_SNAKES):
        print(f"Agent {i}: Reward TB = {mean_rewards[i]:8.2f} | Timelife TB = {mean_timelife[i]:6.2f}")
    
    print("-" * 50)
    print(f"TỔNG THỂ: Reward TB = {np.mean(mean_rewards):8.2f} | Timelife TB = {np.mean(mean_timelife):6.2f}")
    print("="*50)
    
    env.close()

if __name__ == "__main__":
    # Chạy không render để lấy kết quả nhanh
    # evaluate_agents(num_episodes=20, render=False)
    
    # Hoặc chạy có render để xem trực tiếp
    evaluate_agents(num_episodes=1, render=True)
