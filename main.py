import numpy as np
import torch
import gym
import argparse
import csv
import os
import time
from typing import List, Tuple

import utils
import TD3
import coreset

class TDTrainer:
    def __init__(self, args):
        self.args = args
        self.file_name = f"TD3_DCER_{args.coverage_threshold}_{args.env}_{args.seed}"
        
        # 动态核心集大小参数
        self.current_coreset_size = args.n_samples  # 当前核心集大小
        self.min_coreset_size = args.min_coreset_size  # 覆盖半径停止的下限
        self.max_coreset_size = args.n_samples      # 每次蒸馏的最大选择数量
        
        self.setup_seeds()
        self.setup_environment()
        self.setup_policy()
        self.setup_buffers()
        
    def setup_seeds(self):
        """设置随机种子确保可重复性"""
        torch.manual_seed(self.args.seed)
        np.random.seed(self.args.seed)
        
    def setup_environment(self):
        """初始化环境"""
        self.env = gym.make(self.args.env)
        self.env.seed(self.args.seed)
        self.env.action_space.seed(self.args.seed)
        
        self.state_dim = self.env.observation_space.shape[0]
        self.action_dim = self.env.action_space.shape[0] 
        self.max_action = float(self.env.action_space.high[0])
        
    def setup_policy(self):
        """初始化策略网络"""
        policy_config = {
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "max_action": self.max_action,
            "discount": self.args.discount,
            "tau": self.args.tau,
        }
        
        if self.args.policy == "TD3":
            policy_config.update({
                "policy_noise": self.args.policy_noise * self.max_action,
                "noise_clip": self.args.noise_clip * self.max_action,
                "policy_freq": self.args.policy_freq
            })
            self.policy = TD3.TD3(**policy_config)
        else:
            raise ValueError(f"Unsupported policy: {self.args.policy}")
            
        # 加载预训练模型
        if self.args.load_model:
            self.load_model()
    
    def load_model(self):
        """加载模型"""
        policy_file = self.file_name if self.args.load_model == "default" else self.args.load_model
        model_path = f"./models/{policy_file}"
        if os.path.exists(model_path + "_actor"):
            self.policy.load(model_path)
            print(f"Loaded model from {model_path}")
        else:
            print(f"Model not found at {model_path}, starting from scratch")
    
    def setup_buffers(self):
        """初始化经验回放缓冲区"""
        self.replay_buffer = utils.ReplayBuffer(self.state_dim, self.action_dim)
        self.coreset_buffer = utils.ReplayBuffer(self.state_dim, self.action_dim, max_size=int(8e5))
    
    def evaluate_policy(self, eval_episodes: int = 10) -> float:
        """
        评估策略性能
        Args:
            eval_episodes: 评估回合数
        Returns:
            平均奖励
        """
        eval_env = gym.make(self.args.env)
        eval_env.seed(self.args.seed + 100)  # 使用不同的种子进行评估

        total_reward = 0.
        for _ in range(eval_episodes):
            state, done = eval_env.reset(), False
            episode_reward = 0
            while not done:
                action = self.policy.select_action(np.array(state))
                state, reward, done, _ = eval_env.step(action)
                episode_reward += reward
            total_reward += episode_reward

        avg_reward = total_reward / eval_episodes
        eval_env.close()

        print("---------------------------------------")
        print(f"Evaluation over {eval_episodes} episodes: {avg_reward:.3f}")
        print("---------------------------------------")
        return avg_reward
    
    def collect_coreset_samples(self, timestep: int):
        """使用完整 Replay Buffer 的覆盖误差，自适应确定核心集规模。"""
        if timestep > 0 and (timestep + 1) % self.args.coreset_num == 0:
            timings = {}
            t_start = time.perf_counter()
            selected_indices, radius, n_buffer = coreset.KC_selector(
                self.replay_buffer,
                min_samples=self.min_coreset_size,
                max_samples=self.max_coreset_size,
                coverage_threshold=self.args.coverage_threshold,
                state_weight=self.args.state_weight,
                action_weight=self.args.action_weight,
                reward_weight=self.args.reward_weight,
                action_scale=self.max_action,
                timings=timings,
            )
            t_selected = time.perf_counter()
            self.current_coreset_size = len(selected_indices)
            print(f"Coreset timestep={timestep + 1}, size={len(selected_indices)}, "
                  f"buffer_size={n_buffer}, full_buffer_coverage_radius={radius:.4f}, "
                  f"threshold={self.args.coverage_threshold:.4f}")
            # 仍然向同一个历史缓冲区累积数据，不新建任何输出文件。
            for state, action, next_state, reward, not_done in \
                    self.replay_buffer.sample_indices(selected_indices):
                self.coreset_buffer.add(state, action, next_state, reward, 1 - not_done)
            t_end = time.perf_counter()

            # 仅记录日志：不调用任何随机数，不改变训练过程
            self._write_coreset_log({
                "step": timestep + 1,
                "coreset_selected": len(selected_indices),
                "coreset_buffer_size": self.coreset_buffer.size,
                "replay_buffer_size": n_buffer,
                "coverage_radius": radius,
                "coverage_threshold": self.args.coverage_threshold,
                "elapsed_seconds": t_end - self.train_start,
                "interval_seconds": t_end - self.last_log_time,
                "feature_seconds": timings.get("feature_seconds", 0.0),
                "kcenter_greedy_seconds": timings.get("kcenter_seconds", 0.0),
                "buffer_management_seconds": t_end - t_selected,
                "distillation_total_seconds": t_end - t_start,
            })
            self.last_log_time = t_end

    def _init_coreset_log(self):
        """每次运行新建（覆盖）日志文件，与结果 .npy 的覆盖行为一致"""
        self.coreset_log_path = f"./results/{self.file_name}_coreset_log.csv"
        self.coreset_log_fields = [
            "step", "coreset_selected", "coreset_buffer_size", "replay_buffer_size",
            "coverage_radius", "coverage_threshold", "elapsed_seconds", "interval_seconds",
            "feature_seconds", "kcenter_greedy_seconds", "buffer_management_seconds",
            "distillation_total_seconds",
        ]
        with open(self.coreset_log_path, "w", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=self.coreset_log_fields).writeheader()

    def _write_coreset_log(self, row):
        with open(self.coreset_log_path, "a", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=self.coreset_log_fields).writerow(row)

    def dynamic_sampling_ratio(self, timestep):
        """动态调整核心集采样比例"""
        
        total_timesteps = self.args.max_timesteps
        coreset_start = self.args.coreset_num
        
        if timestep < coreset_start:
            return 0.0

        # 随着训练进展逐渐增加核心集使用比例
        progress = (timestep - coreset_start) // coreset_start
        total_progress = max(1, (total_timesteps - coreset_start) // coreset_start)
        ratio = 0.05 + (0.1 / total_progress) * progress  # 从5%逐渐增加到15%
        return min(ratio, 0.15)

    def select_training_buffer(self, timestep: int):
        """改进的缓冲区选择策略"""
        if timestep <= self.args.coreset_num or self.coreset_buffer.size < self.args.batch_size:
            return self.replay_buffer
        
        # 动态调整采样比例
        use_coreset_prob = self.dynamic_sampling_ratio(timestep)
        use_coreset = np.random.rand() < use_coreset_prob
        
        return self.coreset_buffer if use_coreset else self.replay_buffer
    
    def train(self):
        """主训练循环"""
        # 创建必要的目录
        self._create_directories()
        self._init_coreset_log()
        self.train_start = time.perf_counter()   # 运行时间从训练开始（含初始评估）计
        self.last_log_time = self.train_start

        # 初始评估
        evaluations = [self.evaluate_policy()]
        
        state, done = self.env.reset(), False
        episode_reward = 0
        episode_timesteps = 0
        episode_num = 0

        for timestep in range(int(self.args.max_timesteps)):
            episode_timesteps += 1

            # 选择动作（探索或利用）
            action = self.select_action(state, timestep)
            
            # 执行动作
            next_state, reward, done, _ = self.env.step(action)
            done_bool = float(done) if episode_timesteps < self.env._max_episode_steps else 0

            # 存储经验
            self.replay_buffer.add(state, action, next_state, reward, done_bool)
            state = next_state
            episode_reward += reward


            # 训练策略
            if timestep >= self.args.start_timesteps:
                training_buffer = self.select_training_buffer(timestep)
                self.policy.train(training_buffer, self.args.batch_size)

            # 回合结束处理
            if done:
                self._handle_episode_end(timestep, episode_num, episode_timesteps, episode_reward)
                state, done = self.env.reset(), False
                episode_reward = 0
                episode_timesteps = 0
                episode_num += 1

            # 定期评估和保存
            if (timestep + 1) % self.args.eval_freq == 0:
                eval_reward = self.evaluate_policy()
                evaluations.append(eval_reward)
                self._save_results(evaluations)

            # 核心集更新（根据完整经验池覆盖半径确定规模）
            self.collect_coreset_samples(timestep)

    
    def select_action(self, state: np.ndarray, timestep: int) -> np.ndarray:
        """选择动作"""
        if timestep < self.args.start_timesteps:
            # 探索阶段：随机动作
            return self.env.action_space.sample()
        else:
            # 利用阶段：策略动作加噪声
            action = self.policy.select_action(np.array(state))
            noise = np.random.normal(0, self.max_action * self.args.expl_noise, size=self.action_dim)
            return np.clip(action + noise, -self.max_action, self.max_action)
    
    def _create_directories(self):
        """创建必要的目录"""
        os.makedirs("./results", exist_ok=True)
        if self.args.save_model:
            os.makedirs("./models", exist_ok=True)
    
    def _handle_episode_end(self, timestep: int, episode_num: int, episode_timesteps: int, episode_reward: float):
        """处理回合结束"""
        print(f"Total T: {timestep+1} Episode Num: {episode_num+1} "
              f"Episode T: {episode_timesteps} Reward: {episode_reward:.3f}")
    
    def _save_results(self, evaluations: List[float]):
        """保存结果"""
        np.save(f"./results/{self.file_name}", evaluations)
        if self.args.save_model:
            self.policy.save(f"./models/{self.file_name}")
        print(f"Results saved at timestep {len(evaluations) * self.args.eval_freq}")


def main():
    parser = argparse.ArgumentParser()
    # 策略参数
    parser.add_argument("--policy", default="TD3", choices=["TD3"])
    parser.add_argument("--env", default="Hopper-v4")
    parser.add_argument("--seed", default=11, type=int)
    
    # 训练参数
    parser.add_argument("--start_timesteps", default=25000, type=int)
    parser.add_argument("--eval_freq", default=5000, type=int)
    parser.add_argument("--max_timesteps", default=1000000, type=int)
    parser.add_argument("--expl_noise", default=0.1, type=float)
    parser.add_argument("--batch_size", default=256, type=int)
    parser.add_argument("--discount", default=0.99, type=float)
    parser.add_argument("--tau", default=0.005, type=float)
    
    # TD3特定参数
    parser.add_argument("--policy_noise", default=0.2, type=float)
    parser.add_argument("--noise_clip", default=0.5, type=float)
    parser.add_argument("--policy_freq", default=2, type=int)
    
    # 核心集参数
    parser.add_argument("--coreset_num", default=100000, type=int) 
    parser.add_argument("--n_samples", default=80000, type=int,
                        help="Maximum core-set size per collection (upper budget)")
    parser.add_argument("--min_coreset_size", default=20000, type=int)
    parser.add_argument("--coverage_threshold", default=0.3, type=float,
                        help="Max full-buffer chordal radius required to stop; in [0,2]")
    parser.add_argument("--state_weight", default=1.0, type=float)
    parser.add_argument("--action_weight", default=1.0, type=float)
    parser.add_argument("--reward_weight", default=1.0, type=float)
    
    # 模型保存/加载
    parser.add_argument("--save_model", action="store_true")
    parser.add_argument("--load_model", default="")
    
    args = parser.parse_args()

    print("---------------------------------------")
    print(f"Policy: {args.policy}, Env: {args.env}, Seed: {args.seed}")
    print("---------------------------------------")

    # 创建训练器并开始训练
    trainer = TDTrainer(args)
    trainer.train()


if __name__ == "__main__":
    main()