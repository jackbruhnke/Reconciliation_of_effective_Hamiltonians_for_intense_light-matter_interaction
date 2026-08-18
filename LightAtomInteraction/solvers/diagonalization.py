from typing import Union, Tuple
import numpy as np
import scipy as sc
from tqdm import tqdm
from ..floquethamiltonian.builder_HF import HartreeFockBasisFloquetBuilder
from ..floquethamiltonian.builder_eigen import EigenBasisFloquetBuilder


class FloquetDiagonalization:
    def __init__(
        self,
        basis: str,
        FloquetBuilder: Union[HartreeFockBasisFloquetBuilder, EigenBasisFloquetBuilder],
        ncalc: int = 6,
        nprint: int = 2,
        tol: float = 1e-12,
    ):

        assert basis in {"eigen", "hf"}
        assert ncalc >= nprint
        assert FloquetBuilder.H0_energy is not None
        assert FloquetBuilder.H0_photonnumber is not None
        assert FloquetBuilder.V_norm is not None

        self.basis = basis
        self.builder = FloquetBuilder
        self.ncalc = ncalc
        self.nprint = nprint
        self.tol = tol

    def singlepoint_diagonalization(self):
        if self.builder.hamiltonian is None:
            raise ValueError("Need full Hamiltonian in this method")

        eigvals, eigvecs = sc.sparse.linalg.eigs(
            self.builder.hamiltonian,
            k=self.ncalc,
            sigma=0.0,  # Target near-zero eigenvalues
            which="LM",  # Find largest-magnitude eigenvalues of the shifted-inverted problem
            tol=self.tol,
        )

        return eigvals, eigvecs

    def singlepoint_diagonalization_from_partial(
        self, omega: float, E_0: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        self.builder.build_full_from_partial_floquet(omega, E_0)

        eigvals, eigvecs = sc.sparse.linalg.eigs(
            self.builder.hamiltonian,
            k=self.ncalc,
            sigma=0.0,  # Target near-zero eigenvalues
            which="LM",  # Find largest-magnitude eigenvalues of the shifted-inverted problem
            tol=self.tol,
        )

        return (eigvals, eigvecs)

    def sort_and_extract_essential_states(
        self, eigvals: np.ndarray, eigvecs: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        # sort by largest overlap to GS or the entire P space
        normlist = []

        if self.basis == 'hf':
            for j in range(self.ncalc):
                normlist.append(np.abs(eigvecs[self.builder.GS_index, j]) ** 2)
        else:
            for j in range(self.ncalc):
                norm_j = sum([
                    np.abs(eigvecs[i, j])**2 for i in self.builder.P_list
                ])
                normlist.append(norm_j)

        idx = np.flip(np.argsort(normlist))
        eigvals_s = eigvals[idx]
        eigvecs_s = eigvecs[:, idx]

        # truncate by nprint
        eigvals_s = eigvals_s[: self.nprint]
        eigvecs_s = eigvecs_s[:, : self.nprint]

        # sort remaining by energy
        idx2 = np.argsort(np.real(eigvals_s))
        eigvals_s2 = eigvals_s[idx2]
        eigvecs_s2 = eigvecs_s[:, idx2]

        if self.basis == "hf":
            eigvecs_s2 = eigvecs_s2[self.builder.GS_index, :]
        else:
            eigvecs_s2 = eigvecs_s2[self.builder.P_list, :]  # CHECK FOR BUGS!

        return (eigvals_s2, eigvecs_s2)

    def do_frequency_loop(
        self, omega_array: np.ndarray, E_0: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        N_omega = len(omega_array)
        all_eigvals = np.zeros((N_omega, self.nprint), dtype=np.complex128)

        if self.basis == "hf":
            all_eigvecs = np.zeros((N_omega, self.nprint), dtype=np.complex128)
        else:
            all_eigvecs = np.zeros((N_omega, len(self.builder.P_list), self.nprint))

        for i, omega in tqdm(
            enumerate(omega_array), desc="Looping over frequencies", total=N_omega
        ):
            va, ve = self.singlepoint_diagonalization_from_partial(omega, E_0)

            va, ve = self.sort_and_extract_essential_states(va, ve)

            all_eigvals[i, :] = va

            if self.basis == "hf":
                all_eigvecs[i, :] = ve
            else:
                all_eigvecs[i, :, :] = ve

        return (all_eigvals, all_eigvecs)

    def do_intensity_loop(
        self, omega: float, E_0_array: np.ndarray, all_vals: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        N_E_0 = len(E_0_array)

        if all_vals:
            all_eigvals = np.zeros((N_E_0, self.ncalc), dtype=np.complex128)
        else:
            all_eigvals = np.zeros((N_E_0, self.nprint), dtype=np.complex128)

        if self.basis == "hf":
            all_eigvecs = np.zeros((N_E_0, self.nprint), dtype=np.complex128)
        else:
            all_eigvecs = np.zeros((N_E_0, len(self.builder.P_list), self.nprint), dtype=np.complex128)

        for i, E_0 in tqdm(
            enumerate(E_0_array), desc="Looping over intensities", total=N_E_0
        ):
            va, ve = self.singlepoint_diagonalization_from_partial(omega, E_0)
            
            if not all_vals:
                va, ve = self.sort_and_extract_essential_states(va, ve)

            all_eigvals[i, :] = va

            if not all_vals:
                if self.basis == "hf":
                    all_eigvecs[i, :] = ve
                else:
                    all_eigvecs[i, :, :] = ve

        if all_vals:
            return all_eigvals
        else:
            return (all_eigvals, all_eigvecs)
