import customtkinter as ctk
import random
import threading
from tkinter import messagebox
from marlenv.marlenv.wrappers import make_snake, RenderGUI
from train_dqn_new import *
# ===================== THEME =====================
THEME = {
    "bg_main": "#121212",
    "bg_sidebar": "#181818",
    "card_bg": "#1E1E1E",
    "panel_bg": "#141414",

    "accent_blue": "#40C4FF",
    "accent_green": "#00E676",
    "accent_red": "#FF1744",

    "text_main": "#ECEFF1",
    "text_sub": "#9E9E9E",

    "border": "#2A2A2A"
}

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("dark-blue")

# ===================== APP =====================
class ModernSnakeDashboard(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("NEURAL SNAKE :: AI COMMAND CENTER")
        self.geometry("1120x740")
        self.resizable(False, False)

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.frames = {}
        self.nav_buttons = {}
        self.current_frame = None

        self.setup_sidebar()
        self.setup_main_area()
        self.show_frame("Battle")

    # ===================== SIDEBAR =====================
    def setup_sidebar(self):
        self.sidebar = ctk.CTkFrame(self, width=240, fg_color=THEME["bg_sidebar"])
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_rowconfigure(6, weight=1)

        # Logo
        logo = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        logo.grid(row=0, column=0, padx=20, pady=(30, 25), sticky="ew")

        ctk.CTkLabel(
            logo, text="NEURAL",
            font=("Impact", 30),
            text_color=THEME["accent_green"]
        ).pack(anchor="w")

        ctk.CTkLabel(
            logo, text="SNAKE LAB",
            font=("Arial", 13, "bold"),
            text_color=THEME["text_main"]
        ).pack(anchor="w")

        ctk.CTkLabel(
            logo, text="Research Dashboard v3",
            font=("Consolas", 10),
            text_color=THEME["text_sub"]
        ).pack(anchor="w", pady=(5, 0))

        self.create_nav_btn("Battle Arena", "⚔", "Battle", 1)
        self.create_nav_btn("Swarm Evolution", "🧬", "Swarm", 2)
        self.create_nav_btn("Analytics", "📊", "Analytics", 3)

        # Footer
        footer = ctk.CTkFrame(
            self.sidebar,
            fg_color=THEME["panel_bg"],
            corner_radius=12,
            border_width=1,
            border_color=THEME["border"]
        )
        footer.grid(row=6, column=0, padx=15, pady=20, sticky="ew")

        ctk.CTkLabel(
            footer, text="ENGINE STATUS",
            font=("Arial", 9, "bold"),
            text_color="gray"
        ).pack(pady=(10, 4))

        ctk.CTkLabel(
            footer, text="● ONLINE",
            font=("Consolas", 11, "bold"),
            text_color=THEME["accent_green"]
        ).pack(pady=(0, 10))

    def create_nav_btn(self, text, icon, name, row):
        btn = ctk.CTkButton(
            self.sidebar,
            text=f"  {icon}  {text}",
            anchor="w",
            height=46,
            font=("Arial", 14, "bold"),
            fg_color="transparent",
            hover_color="#262626",
            text_color=THEME["text_sub"],
            corner_radius=10,
            command=lambda: self.show_frame(name)
        )
        btn.grid(row=row, column=0, padx=15, pady=6, sticky="ew")
        self.nav_buttons[name] = btn

    # ===================== MAIN =====================
    def setup_main_area(self):
        self.main = ctk.CTkFrame(self, fg_color=THEME["bg_main"])
        self.main.grid(row=0, column=1, sticky="nsew")

        self.frames["Battle"] = BattleFrame(self.main)
        self.frames["Swarm"] = SwarmFrame(self.main)
        self.frames["Analytics"] = AnalyticsFrame(self.main)

    def show_frame(self, name):
        if self.current_frame:
            self.current_frame.pack_forget()

        for btn in self.nav_buttons.values():
            btn.configure(fg_color="transparent", text_color=THEME["text_sub"])

        self.nav_buttons[name].configure(
            fg_color=THEME["card_bg"],
            text_color=THEME["text_main"]
        )

        self.current_frame = self.frames[name]
        self.current_frame.pack(fill="both", expand=True, padx=30, pady=30)

# ===================== BATTLE =====================
class BattleFrame(ctk.CTkFrame):
    def __init__(self, parent):
        super().__init__(parent, fg_color="transparent")
        self.is_running = False # Trạng thái để tránh bấm nút nhiều lần

        # --- Giao diện cũ giữ nguyên ---
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", pady=(0, 20))

        ctk.CTkLabel(header, text="BATTLE ARENA", font=("Impact", 26), text_color=THEME["text_main"]).pack(side="left")
        ctk.CTkLabel(header, text="Competitive Mixed Agents", font=("Arial", 13), text_color=THEME["text_sub"]).pack(side="left", padx=20, pady=6)

        card = ctk.CTkFrame(self, fg_color=THEME["card_bg"], corner_radius=16, border_width=1, border_color=THEME["border"])
        card.pack(fill="both", expand=True)

        cfg = ctk.CTkFrame(card, fg_color="transparent")
        cfg.pack(fill="x", padx=30, pady=30)

        ctk.CTkLabel(cfg, text="MAP SIZE", font=("Arial", 11, "bold"), text_color=THEME["text_sub"]).pack(anchor="w")
        self.map_size = ctk.CTkSegmentedButton(cfg, values=["20x20", "30x30", "40x40"], selected_color=THEME["accent_blue"])
        self.map_size.pack(fill="x", pady=(5, 20))
        self.map_size.set("20x20")

        ctk.CTkLabel(cfg, text="AGENT COUNT (Fixed for 1vs3 Scenario)", font=("Arial", 11, "bold"), text_color=THEME["text_sub"]).pack(anchor="w")
        self.count_lbl = ctk.CTkLabel(cfg, text="4 UNITS", font=("Impact", 20), text_color=THEME["accent_red"])
        self.count_lbl.pack(anchor="e")

        self.scroll = ctk.CTkScrollableFrame(card, label_text="AGENT LOADOUT", label_font=("Arial", 12, "bold"))
        self.scroll.pack(fill="both", expand=True, padx=30, pady=(0, 20))

        # Hiển thị cố định 4 Agent cho kịch bản của bạn
        self.setup_fixed_agents()

        # Nút Launch
        self.launch_btn = ctk.CTkButton(
            card,
            text="▶ LAUNCH BATTLE",
            height=65,
            font=("Impact", 18),
            fg_color=THEME["accent_red"],
            hover_color="#D50000",
            command=self.start_battle_thread # Gọi hàm thread
        )
        self.launch_btn.pack(fill="x", padx=40, pady=25)

    def setup_fixed_agents(self):
        roles = ["UNIT 01: DQN (Main)", "UNIT 02: PPO Agent", "UNIT 03: Hybrid NEAT", "UNIT 04: Greedy Bot"]
        for role in roles:
            row = ctk.CTkFrame(self.scroll, fg_color=THEME["panel_bg"], corner_radius=10)
            row.pack(fill="x", padx=8, pady=5)
            ctk.CTkLabel(row, text=role, font=("Consolas", 13, "bold")).pack(side="left", padx=12, pady=10)
            ctk.CTkLabel(row, text="READY", text_color=THEME["accent_green"]).pack(side="right", padx=12)

    def start_battle_thread(self):
        if self.is_running:
            return
        # Khởi chạy trong luồng riêng để UI không bị treo
        thread = threading.Thread(target=self.run_battle_logic, daemon=True)
        thread.start()

    def run_battle_logic(self):
        self.is_running = True
        self.launch_btn.configure(text="⌛ SIMULATING...", state="disabled")
        
        try:
            # Lấy kích thước map từ UI
            size_str = self.map_size.get() # "20x20"
            size = int(size_str.split('x')[0])

            # 1. Setup Environment
            # Chú ý: Config() phải được định nghĩa trước đó trong code của bạn
            from train_dqn_new import Config # Giả sử tên file chứa Config là main_code
            config = Config()
            config.HEIGHT = size
            config.WIDTH = size

            temp_env, _, _, _ = make_snake(num_envs=1, num_snakes=4, height=size, width=size)

            # 2. Khởi tạo Agents
            ppo_agent = PPOEnemy(
                agent_id=1, 
                model_path="snake_shared_policy_3_snakes_new_reward_ver3.pt", 
                env_instance=temp_env
            )
            hybrid_agent = HybridNEATEnemy(
                agent_id=2, 
                result_pickle_path="hybrid_neat_best.pkl"
            )
            greedy_agent = GreedyEnemy(agent_id=3)

            enemies = [ppo_agent, hybrid_agent, greedy_agent]

            # 3. Khởi tạo Arena
            arena = BattleArena(
                config=config, 
                dqn_model_class=DQN, 
                external_agents=enemies, 
                checkpoint_tag="15500"
            )
            
            # 4. Chạy Battle (render=True nếu muốn mở cửa sổ OpenCV riêng)
            arena.run_battle(num_episodes=20, render=True)
            
            temp_env.close()
            messagebox.showinfo("Success", "Battle Simulation Finished!\nCheck console for detailed metrics.")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to start battle: {str(e)}")
        
        finally:
            self.is_running = False
            self.launch_btn.configure(text="▶ LAUNCH BATTLE", state="normal")

# ===================== SWARM =====================
class SwarmFrame(ctk.CTkFrame):
    def __init__(self, parent):
        super().__init__(parent, fg_color="transparent")
        self.is_running = False

        ctk.CTkLabel(
            self, text="SWARM EVOLUTION",
            font=("Impact", 26),
            text_color=THEME["accent_green"]
        ).pack(anchor="w", pady=(0, 20))

        card = ctk.CTkFrame(
            self,
            fg_color=THEME["card_bg"],
            corner_radius=16,
            border_width=1,
            border_color=THEME["border"]
        )
        card.pack(fill="both", expand=True)

        box = ctk.CTkFrame(card, fg_color="transparent")
        box.pack(expand=True, fill="x", padx=120)

        # Population Size Slider
        ctk.CTkLabel(box, text="POPULATION SIZE",
                     font=("Arial", 12, "bold"),
                     text_color=THEME["text_sub"]).pack(anchor="w")

        self.pop_slider = ctk.CTkSlider(
            box, from_=1, to=20, number_of_steps=19, # Giới hạn lại số lượng để tránh lag
            progress_color=THEME["accent_green"]
        )
        self.pop_slider.pack(fill="x", pady=(10, 30))
        self.pop_slider.set(3)

        # Algorithm Selection
        ctk.CTkLabel(box, text="SELECT SWARM INTELLIGENCE",
                     font=("Arial", 12, "bold"),
                     text_color=THEME["text_sub"]).pack(anchor="w")

        self.algo_menu = ctk.CTkOptionMenu(
            box, values=["Shared PPO", "Hybrid NEAT", "Greedy Swarm", "Random"],
            height=42,
            fg_color=THEME["panel_bg"],
            button_color=THEME["border"]
        )
        self.algo_menu.pack(fill="x", pady=(10, 40))

        # Deploy Button
        self.deploy_btn = ctk.CTkButton(
            box,
            text="▶ DEPLOY SWARM",
            height=65,
            font=("Impact", 18),
            fg_color=THEME["accent_green"],
            text_color="#111",
            command=self.start_swarm_thread
        )
        self.deploy_btn.pack(fill="x")

    def start_swarm_thread(self):
        if self.is_running: return
        thread = threading.Thread(target=self.run_swarm_logic, daemon=True)
        thread.start()

    def run_swarm_logic(self):
        self.is_running = True
        self.deploy_btn.configure(text="⌛ LOADING AGENTS...", state="disabled")
        
        try:
            agent_names = []
            num_snakes = int(self.pop_slider.get())
            algo = self.algo_menu.get()
            
            # 1. Khởi tạo môi trường
            env, _, _, _ = make_snake(num_envs=1, num_snakes=num_snakes, height=20, width=20)
            env = RenderGUI(env) # Kích hoạt GUI

            # 2. Nạp Model tương ứng với lựa chọn UI
            agents = []
            for i in range(num_snakes):
                if algo == "Shared PPO":
                    agent = PPOEnemy(agent_id=i, model_path="snake_shared_policy_3_snakes_new_reward_ver3.pt", env_instance=env)
                elif algo == "Hybrid NEAT":
                    agent = HybridNEATEnemy(agent_id=i, result_pickle_path="hybrid_neat_best.pkl")
                elif algo == "Greedy Swarm":
                    agent = GreedyEnemy(agent_id=i)
                else:
                    agent = None # Chạy random
                agents.append(agent)
                agent_names.append(algo)

            # 3. Vòng lặp thực thi
            obs = env.reset()
            for step in range(1000): # Chạy tối đa 1000 bước
                actions = []
                for i in range(num_snakes):
                    if agents[i] is not None:
                        # Lấy action từ model (giả định hàm get_action có sẵn trong class của bạn)
                        action = agents[i].get_action(obs[i]) 
                    else:
                        action = random.randint(0, 3)
                    actions.append(action)

                obs, rewards, dones, info = env.step(actions)
                env.render(agent_names=agent_names)
                
                if any(dones): # Reset nếu có con chết hoặc kết thúc episode tùy logic của bạn
                    pass 

                time.sleep(0.05) # Delay để mắt người nhìn kịp

            env.close()

        except Exception as e:
            messagebox.showerror("Swarm Error", f"Lỗi thực thi: {str(e)}")
        
        finally:
            self.is_running = False
            self.deploy_btn.configure(text="▶ DEPLOY SWARM", state="normal")

# ===================== ANALYTICS =====================
class AnalyticsFrame(ctk.CTkFrame):
    def __init__(self, parent):
        super().__init__(parent, fg_color="transparent")

        ctk.CTkLabel(
            self, text="ANALYTICS DASHBOARD",
            font=("Impact", 26),
            text_color=THEME["text_main"]
        ).pack(anchor="w", pady=(0, 20))

        for title in ["REWARD CURVE", "LOSS METRICS"]:
            card = ctk.CTkFrame(
                self,
                fg_color=THEME["card_bg"],
                corner_radius=16,
                border_width=1,
                border_color=THEME["border"]
            )
            card.pack(fill="both", expand=True, pady=10)

            ctk.CTkLabel(
                card, text=f"{title} (Coming Soon)",
                text_color="gray"
            ).place(relx=0.5, rely=0.5, anchor="center")

# ===================== RUN =====================
if __name__ == "__main__":
    app = ModernSnakeDashboard()
    app.mainloop()