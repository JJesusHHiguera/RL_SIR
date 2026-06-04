import numpy as np
import collections
import typing as tt
import torch
from dataclasses import dataclass

State = np.ndarray
Action = tuple
BatchTensors = tt.Tuple[
    torch.FloatTensor,   # Estado actual
    torch.LongTensor,   # Acciones
    torch.FloatTensor,       # Recompensa
    torch.BoolTensor,   # Finalizado o truncado
    torch.FloatTensor    # Siguiente estado
]

@dataclass
class Experience:
    state: State
    action: Action
    reward: float
    done_trunc: bool
    new_state: State

class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = collections.deque(maxlen=capacity)

    def __len__(self):
        return len(self.buffer)
    
    def sample(self, batch_size: int) -> tt.List[Experience]:
        indices = np.random.choice(len(self), batch_size, replace=False)
        return [self.buffer[idx] for idx in indices]
    
    def append(self, experience: Experience):
        self.buffer.append(experience)