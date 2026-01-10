# 🐍 Multi-Agent Snake Game

**Multi-Agent Snake Game** là một dự án nghiên cứu và thực nghiệm nhằm **ứng dụng Học Tăng Cường (Reinforcement Learning)** và **Tính Toán Tiến Hóa (Evolutionary Computation)** để giải quyết bài toán **Multi-Agent Snake Game**.

📂 Toàn bộ **báo cáo**, **slide thuyết trình** và **video demo** của dự án có thể được truy cập **[tại đây](https://drive.google.com/drive/folders/19IL5yRXh1VLVJcgOy8d691f4x73CYn7i?usp=sharing)**.


# Hướng dẫn cài đặt môi trường MARL-Snake


https://github.com/user-attachments/assets/c4c741d3-f789-4729-8bcb-f34b39647732



**1. Clone repository**
```
git clone https://github.com/tranthai189765/multi_snake.git
```
**2. Di chuyển vào thư mục môi trường**
```
cd marlenv
```
**3. Cài đặt môi trường (Python 3.10)**
```
pip install -e . --use-pep517
```
**4. Cài đặt phiên bản Gym tương thích**
```
pip install gym==0.23.1
```

```
pip install torch tensorboard neat-python opencv-python gdown
```

**5. Kiểm tra cài đặt**

Sau khi hoàn tất, chạy file kiểm thử để kiểm tra môi trường hoạt động đúng.

```
python test_env.py
```

## 🎮 Luật chơi (Game Rules)

Môi trường **MARL-Snake** tuân theo các luật sau:

- 🍎 **Ăn fruit**  
  Khi rắn ăn được một quả *(fruit)*, **độ dài của rắn sẽ tăng lên**.

- 🐍💥 **Va chạm với rắn khác**  
  Nếu **đầu rắn** va chạm với **đầu hoặc thân** của một con rắn khác, rắn đó **bị loại khỏi môi trường**.

- 🔁☠️ **Tự va chạm**  
  Nếu **đầu rắn** va chạm với **chính thân hoặc đuôi của mình**, rắn sẽ **chết ngay lập tức**.

- 🧱☠️ **Va chạm biên bản đồ**  
  Nếu **đầu rắn** va chạm với **tường / biên bản đồ**, rắn sẽ **chết**.


## 👁️ Dạng quan sát (Observation Types)

Mỗi tác tử quan sát môi trường dưới dạng **lưới hình ảnh (image grid)** với định dạng **NHWC**  
*(Batch Size × Height × Width × Channel)*.

<img width="1173" height="745" alt="image" src="https://github.com/user-attachments/assets/99cdb727-df96-4918-a152-f51d9393f641" />

Tổng cộng **8 kênh quan sát** được định nghĩa như sau:

| Kênh | Tên kênh | Mô tả |
|-----:|----------|-------|
| 1 | 🧱 **Wall** | Vị trí các ô biên *(tường)* của bản đồ |
| 2 | 🍎 **Fruit** | Vị trí các quả thức ăn |
| 3 | 🐍👤 **Other Head** | Vị trí **đầu** của các con rắn khác |
| 4 | 🐍➖ **Other Body** | Vị trí **thân** của các con rắn khác |
| 5 | 🐍🔚 **Other Tail** | Vị trí **đuôi** của các con rắn khác |
| 6 | 🤖🧠 **My Head** | Vị trí **đầu** của chính tác tử |
| 7 | 🤖➖ **My Body** | Vị trí **thân** của chính tác tử |
| 8 | 🤖🔚 **My Tail** | Vị trí **đuôi** của chính tác tử |

## 🚀 Ví dụ khởi tạo môi trường

Dưới đây là ví dụ minh họa cách khởi tạo môi trường **Multi-Agent Snake** với các tham số cơ bản:

```python
import gym
import marlenv
from marlenv.marlenv.wrappers import make_snake, RenderGUI

# Định nghĩa hàm thưởng
REWARD_DICT = {
    'fruit': 1.0,   # Thưởng khi ăn fruit
    'kill': 0.0,    # Thưởng khi loại rắn khác
    'lose': 0.0,    # Phạt khi thua
    'win': 0.0,     # Thưởng khi thắng
    'time': 0.0,    # Thưởng theo thời gian
}

# Khởi tạo môi trường
env, obs_shape, action_shape, properties = make_snake(
    num_envs=1,              # Số lượng môi trường song song
    height=20,               # Chiều cao bản đồ
    width=20,                # Chiều rộng bản đồ
    num_snakes=4,            # Số lượng rắn trên bản đồ
    snake_length=3,          # Độ dài khởi tạo của mỗi rắn
    vision_range=5,          # Tầm nhìn (None nếu quan sát toàn bản đồ)
    frame_stack=1,           # Số khung quan sát được stack
    reward_dict=REWARD_DICT, # Cấu hình hàm thưởng cho môi trường
    render_mode=True         # Bật chế độ render để hiển thị môi trường khi chạy
)

# Wrapper hiển thị và lưu video
env = RenderGUI(
    env,
    save_video=True,
    video_path="battle_results_4.mp4",
    fps=15
)
```

## 📦 Các giá trị trả về

| Thành phần | Kiểu dữ liệu | Mô tả |
|-----------|-------------|-------|
| 🧠 **env** | Environment | Đối tượng môi trường đã được khởi tạo |
| 👁️ **observation_space** | Space | Không gian quan sát sau khi được xử lý |
| 🎮 **action_space** | Space | Không gian hành động của tác tử |
| 🧾 **properties** | dict | Tập các thông tin cấu hình của môi trường |

### 📑 Chi tiết `properties`

| Thuộc tính | Mô tả |
|-----------|------|
| `high` | Giá trị quan sát tối đa |
| `low` | Giá trị quan sát tối thiểu |
| `num_envs` | Số lượng môi trường |
| `num_snakes` | Số lượng rắn được sinh ra |
| `discrete` | `True` nếu không gian hành động là rời rạc |
| `action_info` | `{action_high, action_low}` nếu hành động liên tục hoặc `{action_n}` nếu hành động rời rạc |


# Hàm thưởng tùy chỉnh (Custom Reward Function)

Người dùng có thể tùy chỉnh cấu trúc hàm thưởng khi khởi tạo môi trường.

Ví dụ:
```
custom_reward_func = {
    'fruit': 1.0,  # Thưởng khi ăn trái cây
    'kill': 0.0,   # Thưởng khi giết rắn khác
    'lose': 0.0,   # Phạt khi chết
    'time': 0.0,   # Thưởng theo thời gian sống sót
    'win': 0.0     # Thưởng khi là rắn cuối cùng còn sống
}
```

Mỗi phần thưởng có thể là số thực dương hoặc âm, tùy ý người dùng.

# DQN Training

Baseline Deep Q-Learning (DQN) cho môi trường Multi-Agent Snake. Các agent (rắn) dùng chung một mạng DQN và học theo cơ chế **Centralized Learning**

## Cài đặt thêm

```bash
pip install torch numpy
```

## Các lệnh chạy

### Training

```bash
# Training mới từ đầu
python train_dqn.py --mode train --episodes 5000

# Resume training từ checkpoint (preset mặc định)
python train_dqn.py --mode train --episodes 10000 --resume 4000
```

### Evaluation

```bash
# Đánh giá model tốt nhất (có render)
python train_dqn.py --mode eval --checkpoint best

# Đánh giá checkpoint cụ thể
python train_dqn.py --mode eval --checkpoint 4000 --eval-episodes 10

# Đánh giá không render
python train_dqn.py --mode eval --checkpoint best --no-render
```

## Tham số dòng lệnh

| Tham số | Mặc định | Mô tả |
|---------|----------|-------|
| `--mode` | `train` | Chế độ: `train`, `eval`, hoặc `both` |
| `--episodes` | `5000` | Tổng số episodes training |
| `--resume` | `None` | Resume từ episode cụ thể |
| `--reward-preset` | `default` | Reward preset: `default` hoặc `late_training` (giảm tự hủy) |
| `--checkpoint` | `final` | Checkpoint để eval: `best`, `final`, hoặc số episode |
| `--eval-episodes` | `10` | Số episodes đánh giá |
| `--max-eval-steps` | `500` | Giới hạn steps mỗi episode khi eval |
| `--no-render` | `False` | Tắt render khi eval |

---
# NEAT Training

## Các lệnh chạy

### Training

```bash
python train_neat.py --train
```

### Evaluation

```bash
# Không render – dùng để báo cáo số liệu
python train_neat.py --mode eval --episodes 50
# Render (demo / debug)
python train_ga.py --mode render --episodes 3
```
# PPO Training

## Các lệnh chạy

### Training

```bash
cd ppo
python train.py 
```

### Evaluation

```bash
cd ppo
python infer.py 
```
# 🎮 Giao diện người dùng

```bash
python ui_v4.py 
```
Giao diện hỗ trợ **hai chế độ hoạt động**:

### ⚔️ Battle Arena
- Các agent được điều khiển bởi **những thuật toán khác nhau**
- Thi đấu trực tiếp với nhau trong **cùng một môi trường**
- Phù hợp để **so sánh hiệu năng giữa các thuật toán**

**Hình 1. Giao diện Battle Arena**

<img width="1116" height="767" alt="Battle Arena UI" src="https://github.com/user-attachments/assets/46b75a24-b554-4ee8-9a42-cde810661428" />

---

### 🐜 Swarm
- Tất cả agent được điều khiển bởi **cùng một thuật toán**
- Các agent **tương tác và phối hợp đồng thời** trong môi trường chung
- Phù hợp để phân tích **hành vi tập thể (swarm behavior)**

**Hình 2. Giao diện Swarm**

<img width="1116" height="766" alt="Swarm UI" src="https://github.com/user-attachments/assets/7a2826c1-3436-4ff9-b2c3-973d35cfb924" />






