import numpy as np
from typing import List


class SmallFloquetBuilder:
    def __init__(
        self, H0: np.ndarray, V: np.ndarray, P_list: List[int], Q_list: List[int]
    ):
        self.H0_dense = H0
        self.V_dense = V
        self.hamiltonian_dense = self.H0_dense + self.V_dense
        self.P_list = P_list
        self.Q_list = Q_list
