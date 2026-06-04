import gymnasium as gym
import numpy as np
from replay_buffer import ReplayBuffer, Experience
import torch
import typing as tt
from utils import calc_loss

class Agent:
    def __init__(self, env: gym.Env, exp_buffer: ReplayBuffer, decay_rate: int, GAMMA: float = 0.99):
        # Revisar variables de inicio
        self.env = env
        self.exp_buffer = exp_buffer
        self.GAMMA = GAMMA
        self.optimizer = None
        self.decay_rate = decay_rate
        self.global_steps = 0   # Contador global de pasos

    def epsilon_decay(self, global_steps: int, start_epsilon: float = 1.0, final_epsilon: float = 0.05):
        
        return max(final_epsilon,
                   start_epsilon * np.exp(-1.0 * global_steps/ self.decay_rate))

    # Entrenar un episodio completo y obtener la recompensa
    def run_episode(self, net: torch.nn.Module, device: torch.device, env: gym.Env):
        total_reward = 0.0
        done = False
        state, _ = self.env.reset()
        n_steps = 0
        start_action = np.random.randint(0, 100)   # Aleatorio
        #start_action = 100                          # Constante

        # Ciclo del episodio
        while not done:
            # Se definen cuáles son las acciones válidas
            valid_actions = env.unwrapped.get_valid_actions()
            # Selector de acciones
            epsilon = self.epsilon_decay(self.global_steps) # Definimos epsilon
  
            if n_steps < start_action:
                action = 220
            elif np.random.random() < epsilon:  # Elegir acción con epsilon-greedy                #action = self.env.action_space.sample()
                action = np.random.choice(valid_actions)
            else:
                with torch.no_grad():
                    state_t = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
                    q_values = net(state_t).squeeze(0)

                    # Enmascarar acciones inválidas
                    mask = torch.full((441,), float('-inf')).to(device)    # Crea un tensor de 441 valores con entradas -inf
                    mask[valid_actions] = 0.0   # Pone en 0 las posiciones de las acciones válidas. Sólo estas pueden ser elegidas por argmax
                    q_values = q_values + mask  # Aplicación del filtro
                    
                    action = q_values.argmax().item()

            # Dar un paso en el ambiente
            new_state, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            done = terminated or truncated

            # Guardar experiencia en el buffer
            exp = Experience(state, action, float(reward), done, new_state)
            self.exp_buffer.append(exp)

            # Actualizar estado y el número de pasos
            state = new_state
            n_steps += 1
            self.global_steps += 1
        
        print(f"Semanas: {info["Step number"]} | Cantidad de pasos dados: {n_steps} | " 
              f"Epsilon: {self.epsilon_decay(self.global_steps):.4f} | Pasos globales: {self.global_steps} | "
              f"Beta: {info['Beta']:.4f} | Gamma: {info['Gamma']:.4f}")
        
        return total_reward, info, n_steps
    
    # Configuración del optimizador
    def set_optimizer(self, net: torch.nn.Module, lr=5e-5):
        self.optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    
    # Actualizar red
    def update(self, net: torch.nn.Module, tgt_net: torch.nn.Module, batch_size: int,
               device: torch.device):
        if len(self.exp_buffer) < batch_size:
            return None
        
        batch = self.exp_buffer.sample(batch_size)
        loss = calc_loss(batch, net, tgt_net, device, self.GAMMA)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0) # Cambiar max_norm de ser necesario
        self.optimizer.step()

        return loss.item()