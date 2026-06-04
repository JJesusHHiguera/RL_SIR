import typing as tt
import torch
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt 
#import register
from replay_buffer import Experience, BatchTensors
# from environment.py import Epidemic

# Convertir el batch en un tensor
def batch_to_tensor(batch: tt.List[Experience], device: torch.device) -> BatchTensors:
    states, actions, rewards, dones, new_states = [], [], [], [], []
    for e in batch:
        states.append(e.state)
        actions.append(e.action)
        rewards.append(e.reward)
        dones.append(e.done_trunc)
        new_states.append(e.new_state)
    states_t = torch.as_tensor(np.asarray(states), dtype=torch.float32).to(device)
    actions_t = torch.LongTensor(actions).to(device)
    rewards_t = torch.as_tensor(rewards, dtype=torch.float32).to(device)
    dones_t = torch.BoolTensor(dones).to(device)
    new_states_t = torch.as_tensor(np.asarray(new_states), dtype=torch.float32).to(device)
    return states_t, actions_t, rewards_t, dones_t, new_states_t

# Función de pérdida
def calc_loss(batch: tt.List[Experience], net: torch.nn.Module, tgt_net: torch.nn.Module,
             device: torch.device, GAMMA: float = 0.99) -> torch.Tensor:
    states_t, actions_t, rewards_t, dones_t, new_states_t = batch_to_tensor(batch, device)

    # Q(s,a)
    state_action_values = net(states_t).gather(
        1, actions_t.unsqueeze(-1)
    ).squeeze(-1)

    # Q(s', a')
    with torch.no_grad():
        next_state_values = tgt_net(new_states_t).max(1)[0]
        next_state_values[dones_t] = 0.0
        next_state_values = next_state_values.detach()
    
    # Ecuación de Bellman
    expect_state_action_values = next_state_values * GAMMA + rewards_t
    return torch.nn.SmoothL1Loss()(state_action_values, expect_state_action_values)

# Método para decodificar la acción: 0 -> (-1, -1), 1 -> (-1, -0.9), ..., 440 -> (1, 1).
def decode_action(action_idx):
    a1 = action_idx // 21 - 10  # División entera
    a2 = action_idx % 21 - 10   # Módulo
    return a1 / 10.0, a2 / 10.0

# Evaluación del modelo entrenado
def evaluate_model(net: torch.nn.Module, env: gym.Env, device: torch.device, episodes: int = 1, max_steps: int=1000, start_action: int=0):
    infect_evo = []
    beta_actions = []
    gamma_actions = []

    for episode in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        done = False
        steps = 0

        while not done and steps < max_steps:
            # Se definen cuáles son las acciones válidas
            valid_actions = env.unwrapped.get_valid_actions()
            state_v = torch.as_tensor(np.array(state), 
                      dtype=torch.float32).unsqueeze(0).to(device)
            
            if steps < start_action:
                action = 220
            else:
                with torch.no_grad():
                    q_values = net(state_v).squeeze(0)
                    
                    # Enmascarar acciones inválidas
                    mask = torch.full((441,), float('-inf')).to(device)
                    mask[valid_actions] = 0.0
                    q_values = q_values + mask
                    
                    action = q_values.argmax().item()
            new_state, reward, is_ter, is_trun, info = env.step(action)
            a_beta, a_gamma = decode_action(action)
            beta_actions.append(a_beta)
            gamma_actions.append(a_gamma)
            total_reward += reward
            done = is_ter or is_trun
            state = new_state
            steps+=1

        infect_evo.append(info['History'])
        policy = {"Beta": beta_actions, "Gamma": gamma_actions}
        print(len(infect_evo[0]), steps)

    return total_reward, infect_evo, policy

# Datos de la epidemia sin control
def SIR(vars, t, N: int=1000, beta: float=0.15, gamma: float=0.1):
    S, I, R = vars
    dSdt = -beta * S * I / N
    dIdt = beta * S * I / N - gamma * I
    dRdt = gamma * I
    return [dSdt, dIdt, dRdt]

# Graficar los datos
def plot_results(
        data: list,
        title: str,
        y_label: str,
        x_label: str="Episode",
        size: tuple=(8,5),
        color: str="red",
        marker: str='o',
        save_path: str=None
):
    plt.figure(figsize=size)
    plt.plot(data, marker=marker, color=color)
    plt.title(title)
    plt.ylabel(y_label)
    plt.xlabel(x_label)
    plt.grid(True)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved in {save_path}")
    plt.show()