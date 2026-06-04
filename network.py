import torch.nn as nn

class SimpleDQN(nn.Module):
    def __init__(self, n_actions, state_dim=7):
        # state_dim=6 para una sola reserva, state_dim=7 para dos reservas
        super().__init__()

        self.q_values = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions)
        )
    
    def forward(self, x):
        return self.q_values(x)

        # Arq 1
        # self.q_values = nn.Sequential(
        #     nn.Linear(state_dim, 960),
        #     nn.ReLU(),
        #     nn.Linear(960, n_actions), # Al menos el doble de la salida
        #     nn.ReLU(),
        #     nn.Linear(n_actions, n_actions)
        # )

        # Arq 2
        # self.q_values = nn.Sequential(
        #     nn.Linear(state_dim, 128),
        #     nn.ReLU(),
        #     nn.Linear(128, 256),
        #     nn.ReLU(),
        #     nn.Linear(256, 128),
        #     nn.ReLU(),
        #     nn.Linear(128, n_actions)
        # )

        # Arq 3
        # self.q_values = nn.Sequential(
        #     nn.Linear(state_dim, 128),
        #     nn.ReLU(),
        #     nn.Linear(128, 256),
        #     nn.ReLU(),
        #     nn.Linear(256, 256),
        #     nn.ReLU(),
        #     nn.Linear(256, 128),
        #     nn.ReLU(),
        #     nn.Linear(128, n_actions)
        # )

        # Arq 4
        # self.q_values = nn.Sequential(
        #     nn.Linear(state_dim, 256),
        #     nn.ReLU(),
        #     nn.Linear(256, 256),
        #     nn.ReLU(),
        #     nn.Linear(256, 256),
        #     nn.ReLU(),
        #     nn.Linear(256, n_actions)
        # )