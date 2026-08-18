from . import config as cf
import numpy as np
from typing import List, Union

def E_0_to_I_0(E_0: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    return 0.5 * cf.c * cf.eps_0 * (E_0 / cf.V_per_m_to_au) ** 2

def I_0_to_E_0(I_0: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    return np.sqrt(2 * I_0 / (cf.c * cf.eps_0)) * cf.V_per_m_to_au

def reverse(lst: List) -> List:
    new_lst = lst[::-1]
    return new_lst

def gaussian_envelope(fwhm, t):
    return np.exp(-0.5*np.log(2) * (2*t/fwhm)**2)

def coeff_func(H: np.ndarray, psi: np.ndarray) -> np.ndarray:
    return -1.0j * np.dot(H, psi)


def do_RK4_timeindependent_H(hamiltonian: np.ndarray, time: np.ndarray, dt: float, coeff_vec: np.ndarray) -> np.ndarray:

    for n in range(len(time[:-1])):

        C_n = coeff_vec[:, n]

        k_1 = coeff_func(hamiltonian, C_n)
        k_2 = coeff_func(hamiltonian, C_n + dt * k_1 / 2)
        k_3 = coeff_func(hamiltonian, C_n + dt * k_2 / 2)
        k_4 = coeff_func(hamiltonian, C_n + dt * k_3)

        coeff_vec[:, n + 1] = C_n + dt / 6 * (k_1 + 2 * k_2 + 2 * k_3 + k_4)

    return coeff_vec