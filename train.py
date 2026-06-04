import numpy as np
import torch
import gymnasium as gym
import matplotlib.pyplot as plt
from scipy.integrate import odeint
import os
import csv
import argparse

import importlib
import register
importlib.reload(register)

#import register
from replay_buffer import ReplayBuffer, Experience
from network import SimpleDQN
from dqn_agent import Agent
from utils import plot_results, SIR

def main(args):
    # Crear carpetas para guardar:
    os.makedirs("models", exist_ok=True) # modelos
    os.makedirs("Results", exist_ok=True)   # reultados
    os.makedirs("Results/Data", exist_ok=True)  # archivos csv
    os.makedirs("Results/Plots", exist_ok=True) # gráficas

    # Variables de inicialización
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = gym.make("SIR-v0", N=args.N, dt=args.dt, beta_0=args.beta_0,
                   gamma_0=args.gamma_0, t_final=args.t_final)    # Entorno
    exp_buffer = ReplayBuffer(capacity=50000)   # Buffer
    agent = Agent(env=env, exp_buffer=exp_buffer, GAMMA=args.disc_factor, decay_rate=args.decay_rate)  # Agente

    # Redes neuronales
    n_actions = env.action_space.n  # Número de acciones
    policy_net = SimpleDQN(n_actions).to(device)
    target_net = SimpleDQN(n_actions).to(device)   # Red objetivo
    target_net.load_state_dict(policy_net.state_dict()) # Carga los parámetros de la red original
    agent.set_optimizer(policy_net) # Configuración del optimizador

    # Ciclo de entrenamiento
    episodes = args.episodes
    sync_steps = args.sync_steps # Número de pasos a los que se sincronizarán las redes
    batch_size = args.batch_size # Tamaño del batch
    rewards_vs_episode = []
    loss_vs_episode = []
    infec_evo = []  # Evolución del número de infectados en el episodio
    training_log = []   # Información completa del episodio

    # Warmup para llenar el buffer con experiencias aleatorias
    print("Llenando buffer...")
    while len(agent.exp_buffer) < batch_size:
        state, _ = env.reset()
        done = False
        while not done:
            valid_actions = env.unwrapped.get_valid_actions()
            action = np.random.choice(valid_actions)
            new_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            exp = Experience(state, action, float(reward), done, new_state)
            agent.exp_buffer.append(exp)
            state = new_state
    print(f"Buffer listo: {len(agent.exp_buffer)} experiencias")   

    for episode in range(episodes):
        reward, info, steps_episode = agent.run_episode(policy_net, device, env)
        history = info['History']
        episode_loss = []
        updates_per_episode = min(steps_episode, 50)

        for _ in range(updates_per_episode):
            loss = agent.update(policy_net, target_net, batch_size, device)
            if loss is not None:
                episode_loss.append(loss)

        # Guardar resultados en listas
        rewards_vs_episode.append(reward)
        avg_loss = np.mean(episode_loss) if episode_loss else 0.0
        loss_vs_episode.append(avg_loss)

        training_log.append({
            "Episode": episode,
            "Reward": reward,
            "Loss": avg_loss,
            "Steps": steps_episode,
            "Weeks": info['Step number'],
            "Epsilon": agent.epsilon_decay(agent.global_steps),
            "Final_beta": info['Beta'],
            "Final_gamma": info['Gamma'],
            "Beta_resour": info['Beta resources capacity'],
            "Gamma_resour": info['Gamma resources capacity'],
            "Beta_history": info['Beta history'],
            "Gamma_history": info['Gamma history'],
            "Global_steps": agent.global_steps
        })

        # Sincronización entre las redes
        if agent.global_steps % sync_steps == 0:
            target_net.load_state_dict(policy_net.state_dict())
        
        # Guardado de los modelos
        if episode % 50 == 0 and episode > 0:
            torch.save(policy_net.state_dict(), f"models/dqn_sir_ep{episode}.pth")

        # Guardado de la evolución de los infectados en los 10 episodios finales
        if episode > episodes - 11:
            infec_evo.append(history)
        print(f"Episode {episode}, Reward: {reward:.4f}, Loss: {avg_loss:.4f}")
              #f"Beta resources left: {info['Beta resources capacity']:.2f}, Gamma resources left: {info['Gamma resources capacity']:.2f}")

    with open(f"Results/Data/training_log_{args.file_name}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=training_log[0].keys())
        writer.writeheader()
        writer.writerows(training_log)

    # Grafica de los resultados
    plot_results(rewards_vs_episode, "Rewards per episode in training", "Reward", save_path="Results/Plots/rewards_train_"+f"{args.file_name}"+".png")   # Recompensas

    plot_results(loss_vs_episode, "Loss per episode in training", "Loss", save_path="Results/Plots/loss_"+f"{args.file_name}"+".png")   # Pérdida

    # Epidemia sin control
    no_control = odeint(SIR, [999, 1, 0], np.linspace(0, 250, 100))

    # Grafica de la evolución de los infectados
    plt.figure(figsize=(8,5))
    plt.plot(np.linspace(0, 250, 100), no_control[:,1], label="No control")
    for idx, infect in enumerate(infec_evo):
        plt.plot(infect, label=f'Episode {episodes - 10 + idx}')
    plt.title('Evolution of infected people per episode')
    plt.xlabel('Week')  # Ajustar según sea necesario
    plt.ylabel('Infected')
    plt.legend()
    plt.savefig("Results/Plots/Infected_evolution_"+f"{args.file_name}"+".png")
    plt.show()

# Agregamos manejo de argumentos
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Training for DQN in SIR environment")
    
    # Entrenamiento
    train_group = parser.add_argument_group("Training")
    train_group.add_argument("--episodes", default=1000, type=int, help="Number of episodes, default=1000")
    train_group.add_argument("--sync_steps", default=500, type=int, help="Number of steps to syncrinize the nets, default=1000")
    train_group.add_argument("--batch_size", default=64, type=int, help="The size of the batch, default=64")

    # Ambiente
    env_group = parser.add_argument_group("Environment")
    env_group.add_argument("--N", default=1000, type=int, help="Size of the population, default=1000")
    env_group.add_argument("--dt", default=250, type=int, help="Temporal steps in the simulation, default=250")
    env_group.add_argument("--beta_0", default=0.15, type=float, help="Starting contact rate, default=0.15")
    env_group.add_argument("--gamma_0", default=0.1, type=float, help="Starting recovery rate, default=0.1")
    env_group.add_argument("--t_final", default=250, type=int, help="Maximum time for the simulation, default=250")

    # Agente
    agent_group = parser.add_argument_group("Agent")
    #agent_group.add_argument("--start_action", default=0, type=int, help="The agent takes some steps to start doing actions by itself, default=0")
    agent_group.add_argument("--disc_factor", default=0.99, type=float, help="Discount factor, denoted as gamma, default=0.99")
    agent_group.add_argument("--decay_rate", default=246000, type=int, help="How fast is epsilon decaying?, default=246000")

    # Guardado
    save_group = parser.add_argument_group("Saving")
    save_group.add_argument("--file_name", default="", type=str, help="Enter an additional word to identify the files and plots. Default enter is empty.")
    # Obtenemos el espacio de nombres
    args = parser.parse_args()

    # Ejecutamos el entrenamiento con los argumentos definidos anteriormente
    main(args)