import numpy as np
import gymnasium as gym
from scipy.integrate import odeint
from utils import SIR, decode_action

class Epidemic(gym.Env):
    
    def __init__(
            self, N: int = 1000,
            dt: int = 100,
            beta_0: float = 0.15,
            gamma_0: float = 0.1,
            t_final: int = 250
            ):
        
        # Parámetros definidos en el constructor
        self.N = N  # Población
        self.dt = dt    # Cantidad de observaciones que se harán en el tiempo
        self.beta_0 = beta_0    # Tasa de transmisión inicial
        self.gamma_0 = gamma_0  # Tasa de recuperación inicial
        self.t_final = t_final  # Marca el fin de la simulación

        # Parámetros no definidos al principio
        self.init_cond = [self.N - 1, 1, 0] # S0, I0, R0
        self.T = np.linspace(0, self.t_final, self.dt) # Tiempo de la simulación
        self.count = 0  # Contador
        self.rho_beta = 1 # Cantidad restante de recursos de la reserva para modificar beta (inicia en 100%)
        self.rho_gamma = 1  # para modificar gamma
        # Creamos una copia de los valores beta y gamma para modificarlos en cada paso que se dé
        self.beta = self.beta_0
        self.gamma = self.gamma_0
        
        # Estado inicial
        self.S = self.init_cond[0]  # Suceptibles
        self.I = self.init_cond[1]  # Infectados
        self.R = self.init_cond[2]  # Recuperados

        # Registros de:
        self.I_hist = [self.I]  # Infectados
        self.beta_hist = [self.beta_0]   # Valores de beta
        self.gamma_hist = [self.gamma_0]    # Valores de gamma

        # Valor máximo del sistema sin control
        no_control = odeint(self.SIR, self.init_cond, self.T)
        self.I_max_nc = max(no_control[:,1])

        # Cambio en el espacio de acciones: la acción es invertir una cierta cantidad en contener modificar beta
        self.action_space = gym.spaces.Discrete(21*21)
        # Definimos el espacio de observaciones: (S/N, I/N, R/N, rho_beta, rho_gamma, beta, gamma)
        self.observation_space = gym.spaces.Box(    
            low=np.array([0., 0., 0., 0., 0., (2/3)*self.beta_0, self.gamma_0], dtype=np.float32),
            high=np.array([1., 1., 1., 1., 1., self.beta_0, 1.], dtype=np.float32),
            #shape=(7,),
            dtype=np.float32
        ) 

    # Método que crea el sistema de ecuaciones diferenciales
    def SIR(self, vars, t):
        S, I, R = vars
        dSdt = - self.beta * S * I / self.N
        dIdt = self.beta * S * I / self.N - self.gamma * I
        dRdt = self.gamma * I
        return np.array([dSdt, dIdt, dRdt])
    
    # Definimos la función de saturación para beta
    def saturation_beta(self, action_beta: float, K: float = 1/3):
        # Toma la acción y la eficiencia para calcular la función
        return action_beta / (K + abs(action_beta))
    
    # Definimos la función de saturación para gamma
    def saturation_gamma(self, action_gamma: float, r: float = 3, h: float = 3):
        # Toma la acción, y los valores r y h
        return (r*action_gamma)/(1 + h*abs(action_gamma))

    def _get_obs(self):
        # Obtenemos el estado normalizado en el que se encuentra el sistema
        return np.array([
            self.S / self.N,
            self.I / self.N,
            self.R / self.N,
            self.rho_beta,
            self.rho_gamma,
            self.beta,
            self.gamma
        ], dtype=np.float32)
    
    def _get_action(self):
        # Obtiene una muestra del espacio de acciones
        return self.action_space.sample()

    def _get_info(self):
        # Información relacionada al sistema
        return {
            "Step number": str(self.count),
            "History": self.I_hist,
            "Beta resources capacity": self.rho_beta,
            "Gamma resources capacity": self.rho_gamma,
            "Beta history": self.beta_hist,
            "Gamma history": self.gamma_hist,
            "Beta": self.beta,
            "Gamma": self.gamma,
        }
    
    def get_valid_actions(self):
        valid = []
        for idx in range(441):
            a_beta, a_gamma = decode_action(idx)
            new_rho_beta = self.rho_beta - a_beta
            new_rho_gamma = self.rho_gamma - a_gamma

            
            if 0 <= new_rho_beta <= 1.0 and 0 <= new_rho_gamma <= 1.0:
                valid.append(idx)
        return valid
    
    def reset(self, *, seed=None, options=None):
        # Inicializa la semilla si se proporciona
        super().reset(seed=seed)

        # Hagamos que el sistema vuelva al estado inicial
        self.init_cond = [self.N - 1, 1, 0]
        self.S, self.I, self.R = self.init_cond
        self.observation = np.array([[self.S, self.I, self.R]])
        self.count = 0
        self.beta = self.beta_0
        self.gamma = self.gamma_0
        self.I_hist = [self.I]
        self.beta_hist = [self.beta_0]
        self.gamma_hist = [self.gamma_0]
        self.rho_gamma = 1
        self.rho_beta = 1

        # Nos aseguramos de que el sistema volvió a las condiciones iniciales
        obs = self._get_obs()
        info = self._get_info()
        return obs, info

    def step(self, action: int):
        # Obtenemos la acción y la separamos
        a_beta, a_gamma = decode_action(action)

        # Se calculan las nuevas reservas
        self.rho_beta = np.clip(self.rho_beta - a_beta, 0.0, 1.0)
        self.rho_gamma = np.clip(self.rho_gamma - a_gamma, 0.0, 1.0)

        nu_beta = 1 - self.saturation_beta(a_beta)
        nu_gamma = 1 + self.saturation_gamma(a_gamma)
        self.observation = odeint(self.SIR, self.init_cond, self.T[self.count: self.count + 2])    # Tomamos los primeros dos valores del arreglo T
        self.observation = np.clip(self.observation, 0, self.N) # La observación debe estar dentro de los límites posibles
        # Validación del ODE
        if np.any(np.isnan(self.observation)) or np.any(np.isinf(self.observation)):
            self.observation = np.array([[self.S, self.I, self.R]])
            return self._get_obs(), -30.0, True, False, self._get_info()    # Penalización por salir de los límites
        
        self.count += 1     # En cada paso, el contador aumenta 1 para recorrer los índices inicial y final del fragmento de T
        self.beta *= nu_beta # Modificamos el valor de beta
        self.gamma *= nu_gamma  # Hacemos lo mismo con el valor de gamma

        # Limitamos los valores de beta y gamma
        self.beta = np.clip(self.beta, (2/3)*self.beta_0, self.beta_0)
        self.gamma = np.clip(self.gamma, self.gamma_0, 1)

        self.init_cond = self.observation[-1]      # Actualizamos la condición inicial
        self.S, self.I, self.R = self.observation[-1]   # Cada entrada le corresponde a una variable
        self.I_hist.append(int(self.I))
        self.beta_hist.append(float(self.beta))
        self.gamma_hist.append(float(self.gamma))

        # Revisemos si el sistema ha finalizado
        terminated = True if self.count + 1 == len(self.T) else False

        # Revisemos si el sistema se ha truncado
        truncated = len(self.I_hist) >= 3 and all(v < 1 for v in self.I_hist[-3:])

        # Obtenemos la observación
        observation = self._get_obs()
        
        # Información del sistema
        info = self._get_info()

        # Definimos las recompensas
        r_infec = -1.0 * (self.I / self.N)    # Penalización por infectados actuales
        r_interv = -0.1 * (abs(a_beta) + abs(a_gamma))    # Ponderación de las acciones
        r_sup = 0.1     # Incentivo por no hacer que el número de infectados explote
        reward = r_infec + r_interv + r_sup #+ r_rho # Recompensa por paso

        if terminated or truncated:
            if max(self.I_hist) < self.I_max_nc:
                res_left = (self.rho_beta + self.rho_gamma) / 2.0     # Promedio de la reserva restante (dos reservas)
                reward += 20.0 + 10.0 * res_left    # Buen manejo 
            else:
                reward -= 20    # Mal manejo: es mejor no hacer control

            reward += -5.0 * max(self.I_hist) / self.N  # Ponderación para el número máximo de infectados

        return observation, reward, terminated, truncated, info