import numpy as np
import torch
from typing import List, Tuple, Optional

class ReplayBuffer:
    """经验回放缓冲区"""
    
    def __init__(self, state_dim: int, action_dim: int, max_size: int = int(1e5)):
        self.max_size = max_size
        self.ptr = 0
        self.size = 0

        # 初始化存储数组
        self.state = np.zeros((max_size, state_dim))
        self.action = np.zeros((max_size, action_dim))
        self.next_state = np.zeros((max_size, state_dim))
        self.reward = np.zeros((max_size, 1))
        self.not_done = np.zeros((max_size, 1))

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def add(self, state: np.ndarray, action: np.ndarray, 
            next_state: np.ndarray, reward: float, done: float):
        """添加经验到缓冲区"""
        self.state[self.ptr] = state
        self.action[self.ptr] = action
        self.next_state[self.ptr] = next_state
        self.reward[self.ptr] = reward
        self.not_done[self.ptr] = 1.0 - done

        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """随机采样一批经验"""
        #indices = np.random.randint(0, self.size, size=batch_size)
        indices = np.random.choice(self.size, size=batch_size, replace=False)
        return self._get_samples_by_indices(indices)

    def sample_indices(self, indices: List[int]) -> List[Tuple]:
        """根据指定索引采样经验"""
        samples = []
        for idx in indices:
            sample = (
                self.state[idx],
                self.action[idx], 
                self.next_state[idx],
                self.reward[idx][0],
                self.not_done[idx][0]
            )
            samples.append(sample)
        return samples

    def sample_all(self) -> Tuple[torch.Tensor, ...]:
        """获取所有经验（用于核心集选择）"""
        return self._get_samples_by_indices(range(self.size))

    def _get_samples_by_indices(self, indices: List[int]) -> Tuple[torch.Tensor, ...]:
        """根据索引获取样本并转换为Tensor"""
        return (
            torch.FloatTensor(self.state[indices]).to(self.device),
            torch.FloatTensor(self.action[indices]).to(self.device),
            torch.FloatTensor(self.next_state[indices]).to(self.device),
            torch.FloatTensor(self.reward[indices]).to(self.device),
            torch.FloatTensor(self.not_done[indices]).to(self.device)
        )
