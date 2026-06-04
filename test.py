import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import odeint
import torch
import csv
import argparse

import importlib
import register
importlib.reload(register)
from network import SimpleDQN
from utils import evaluate_model, plot_results, SIR

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Testing the agent trained in train.py")

    # Ambiente
    env_group = parser.add_argument_group("Environment")
    env_group.add_argument("--N", default=1000, type=int, help="Size of the population, default=1000")
    env_group.add_argument("--dt", default=250, type=int, help="Temporal steps in the simulation, default=250")
    env_group.add_argument("--beta_0", default=0.15, type=float, help="Starting contact rate, default=0.15")
    env_group.add_argument("--gamma_0", default=0.1, type=float, help="Starting recovery rate, default=0.1")
    env_group.add_argument("--t_final", default=250, type=int, help="Maximum time for the simulation, default=250")

    # Modelo
    model_group = parser.add_argument_group("Model")
    model_group.add_argument("--model", default=None, type=str, help="Choose a model from models folder and introduce its name")

    # Agente
    agent_group = parser.add_argument_group("Agent")
    agent_group.add_argument("--start_action", default=0, type=int, help="The agent takes some steps to start doing actions by itself, default=0")

    # Guardado
    save_group = parser.add_argument_group("Saving")
    save_group.add_argument("--file_name", default="", type=str,
                            help="Enter an additional word to identify the files and plots. Default enter is empty.")

    # Obtenemos el espacio de nombres
    args = parser.parse_args()

    # Verifiquemos que sí hay un modelo:
    if args.model is None:
        raise ValueError("Please select a model to test.")

    # Configuración inicial
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = gym.make("SIR-v0", N=args.N, dt=args.dt, beta_0=args.beta_0,
                   gamma_0=args.gamma_0, t_final=args.t_final)    # Entorno

    # Cargar modelo
    n_actions = env.action_space.n
    policy_net = SimpleDQN(n_actions).to(device)
    policy_net.load_state_dict(torch.load(f"models/{args.model}.pth", map_location=device))   # Ejemplo
    policy_net.eval()

    # Evaluar modelo
    test_reward, infected, policy = evaluate_model(policy_net, env, device, start_action=args.start_action)
    print(f"Infected values in testing: {infected}")

    # Recompensa en evaluación
    print(f"Reward in testing: {test_reward:.2f}")

    # Epidemia sin control
    no_control = odeint(SIR, [999, 1, 0], np.linspace(0, 250, 100))

    # Grafica de la evolución de los infectados
    plt.figure(figsize=(8,5))
    plt.plot(np.linspace(0, 250, 100), no_control[:,1], label="No control")
    for idx, history in enumerate(infected):
        plt.plot(history, label=f'Testing')
    plt.title('Evolution of infected people per episode in testing')
    plt.xlabel('Week')  # Ajustar según sea necesario
    plt.ylabel('Infected')
    plt.legend()
    plt.savefig("Results/Plots/Infected_evolution_"+f"{args.file_name}"+".png")
    plt.show()

    # Gráfica de las acciones tomadas
    plt.figure(figsize=(8,5))
    plt.plot(policy["Beta"], label="Beta actions")
    plt.plot(policy["Gamma"], label="Gamma actions")
    plt.title('Actions taken by the agent in testing')
    plt.xlabel('Week')
    plt.ylabel('Action')
    plt.legend()
    plt.savefig("Results/Plots/Actions_"+f"{args.file_name}"+".png")
    plt.show()
