import numpy as np
import scipy as sc
from ..floquethamiltonian import EigenBasisFloquetBuilder, SmallFloquetBuilder
from typing import Optional, Union


class EffectiveHamiltonianBuilder:
    def __init__(
        self,
        floquetobject: Union[EigenBasisFloquetBuilder, SmallFloquetBuilder],
        energy: complex = 0.0j,
    ):

        if not isinstance(
            floquetobject, (SmallFloquetBuilder, EigenBasisFloquetBuilder)
        ):
            raise NotImplementedError(
                "Your Floquet Hamiltonian does not belong to a recognized class. "
                "Supported classes are 'SmallFloquetBuilder' and 'EigenBasisFloquetBuilder'."
            )

        if isinstance(floquetobject, EigenBasisFloquetBuilder):
            if floquetobject.H0 is None or floquetobject.V is None:
                if floquetobject.H0_dense is None or floquetobject.V_dense is None:
                    raise ValueError(
                        f"The Floquet Hamiltonian has not been constructed yet. "
                        f"Please call '{floquetobject.__class__.__name__}.build_floquet(omega: float, E_0: float)' first."
                    )

        self.floquet = floquetobject
        self.E = energy
        self._lu = None

        if self.floquet.H0_dense is None:
            self.floquet.H0_dense = self.floquet.H0.toarray()
        if self.floquet.V_dense is None:
            self.floquet.V_dense = self.floquet.V.toarray()
        if self.floquet.hamiltonian_dense is None:
            self.floquet.hamiltonian_dense = (
                self.floquet.H0_dense + self.floquet.V_dense
            )

        PP = np.ix_(self.floquet.P_list, self.floquet.P_list)
        PQ = np.ix_(self.floquet.P_list, self.floquet.Q_list)
        QP = np.ix_(self.floquet.Q_list, self.floquet.P_list)
        QQ = np.ix_(self.floquet.Q_list, self.floquet.Q_list)

        self.PP = PP
        self.PQ = PQ
        self.QP = QP
        self.QQ = QQ

        #self.PH0P: np.ndarray = self.floquet.H0_dense[self.PP]
        self.PHP: np.ndarray = self.floquet.hamiltonian_dense[self.PP]
        self.PH0P: np.ndarray = np.diag(np.diag(self.PHP))
        self.PVP: np.ndarray = self.PHP - self.PH0P

        self.QHQ: np.ndarray = self.floquet.hamiltonian_dense[self.QQ]
        self.PVQ: np.ndarray = self.floquet.hamiltonian_dense[self.PQ]
        self.QVP: np.ndarray = self.floquet.hamiltonian_dense[self.QP]

        self.QH0Q: np.ndarray = np.diag(np.diag(self.QHQ))
        self.QVQ: np.ndarray = self.QHQ - self.QH0Q
        self.QVQ_sparse : sc.sparse.spmatrix = sc.sparse.csr_matrix(self.QVQ)


        #self.PVP: np.ndarray = self.floquet.V_dense[self.PP]
        #self.PVQ: np.ndarray = self.floquet.V_dense[self.PQ]
        #self.QVP: np.ndarray = self.floquet.V_dense[self.QP]
        #self.QH0Q: np.ndarray = self.floquet.H0_dense[self.QQ]

        self.P = np.eye(len(self.floquet.P_list))

        # Initialized in EKKD method
        self.PVQ1: Optional[np.ndarray] = None
        self.Q1VP: Optional[np.ndarray] = None

        self.valid_H_eff: set = set(
            {
                "Heff0_perturbative",
                "H_RS",
            }
        )  # extend if new methods are implemented

    def compute_Heff0_perturbative(self, order: int = 4, return_list: bool = False, return_chi: bool = False):
        assert order > 1, "Should at least be second order."
        
        H_eff_terms = []
        H_eff_terms.append(self.PH0P)  # 0th order
        H_eff_terms.append(self.PVP)  # 1st order

        G_0 = 1 / (self.E - np.diag(self.QH0Q))

        Omega_terms = []

        Q_dim = len(self.floquet.Q_list)
        P_dim = len(self.floquet.P_list)

        # we will pre-calculate this
        multiply_energies = np.zeros((Q_dim, P_dim), dtype=np.complex128)
        for q in range(Q_dim):
            for p in range(P_dim):
                multiply_energies[q, p] = 1 / (self.E - self.QH0Q[q, q])

        PVQ_G_0 = self.PVQ * G_0
        H_eff_terms.append(PVQ_G_0 @ self.QVP)  # 2nd order
        Omega_terms.append(multiply_energies*self.QVP)

        if order > 2:
            QVQ_G_0 = self.QVQ * G_0
            for n in range(2, order):
                middle_list = [QVQ_G_0 for _ in range(1, n)]
                total_list = [PVQ_G_0] + middle_list + [self.QVP]

                n_th_order_term = np.linalg.multi_dot(total_list)
                H_eff_terms.append(n_th_order_term)
                Omega_terms.append(multiply_energies 
                                   * (self.QVQ_sparse @ Omega_terms[n - 2]))

        if return_list and return_chi:
            return H_eff_terms, Omega_terms
        elif return_list and (not return_chi):
            return H_eff_terms
        elif (not return_list) and return_chi:
            return sum(H_eff_terms), sum(Omega_terms)
        else:
            return sum(H_eff_terms)


    def compute_H_RS(
        self, order: int = 4, return_list: bool = False, return_chi: bool = False, pole_approximation: bool = False
    ):
        assert order > 1, "Lowest possible order is second order."
        H_eff_terms = [self.PH0P, self.PVP]
        Omega_terms = []

        Q_dim = len(self.floquet.Q_list)
        P_dim = len(self.floquet.P_list)

        # we will pre-calculate this
        multiply_energies = np.zeros((Q_dim, P_dim), dtype=np.complex128)
        for q in range(Q_dim):
            for p in range(P_dim):
                multiply_energies[q, p] = 1 / (self.PH0P[p, p] - self.QH0Q[q, q])

        # first order Omega^{(1)}
        Omega_1 = self.QVP * multiply_energies
        Omega_terms.append(Omega_1)
        H_eff_terms.append(self.PVQ @ Omega_terms[0])  # second order H_eff

        if order > 2:
            # second order Omega^{(2)}
            if pole_approximation:
                Omega_2 = (
                    self.QVQ_sparse @ Omega_terms[0]
                ) * multiply_energies
            else:
                Omega_2 = (
                    self.QVQ_sparse @ Omega_terms[0] - Omega_terms[0] @ self.PVP
                ) * multiply_energies
            
            Omega_terms.append(Omega_2)
            H_eff_terms.append(self.PVQ @ Omega_terms[1])  # third order H_eff

        if order > 3:
            for n in range(3, order):
                Omega_n_part1 = self.QVQ_sparse @ Omega_terms[n - 2]

                if pole_approximation:
                    beyond_pole_n_part2 = 0
                else:
                    beyond_pole_n_part2 = sum(
                        [
                            np.linalg.multi_dot(
                                [Omega_terms[n - m - 1], self.PVQ, Omega_terms[m - 2]]
                            )
                            for m in range(2, n)
                        ]
                    )  # must be split up like this because of list indexing reasons.

                Omega_n_part2 = Omega_terms[n - 2] @ self.PVP + beyond_pole_n_part2

                Omega_terms.append((Omega_n_part1 - Omega_n_part2) * multiply_energies)
                H_eff_terms.append(self.PVQ @ Omega_terms[n - 1])

        if return_list and return_chi:
            return H_eff_terms, Omega_terms
        elif return_list and (not return_chi):
            return H_eff_terms
        elif (not return_list) and return_chi:
            return sum(H_eff_terms), sum(Omega_terms)
        else:
            return sum(H_eff_terms)