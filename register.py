import gymnasium as gym
from environment import Epidemic

# Registro universal
if "SIR-v0" not in gym.envs.registry:
    gym.register(
        id="SIR-v0",
        entry_point="environment:Epidemic",
    )

    if __name__ == "__main__":
        # Prueba
        env = gym.make("SIR-v0")
        print("Registro exitoso")