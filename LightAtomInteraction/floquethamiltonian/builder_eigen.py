from typing import List, Tuple, Optional
from .builder_base import FloquetBuilderBase
from ..data.import_data_eigen import AtomicDataEigen
import numpy as np
import scipy as sc
import itertools
from .angular_momentum import zmat_to_xmat_circ
from .atom_photon_basis import AtomPhotonBasisConstructor
import warnings


class EigenBasisFloquetBuilder(FloquetBuilderBase):
    def __init__(
        self,
        data: AtomicDataEigen,
        polarization: str,
        essential_states: List[Tuple[int, int, int]],
        N_trunc: int,
        plot: bool = False,
        to_dense: bool = False,
        which_to_dense: Optional[set[str]] = None,
        H_eff_scan: bool = False,
        velocitygauge: bool = False,
    ):

        # only two polarization states are implemented.
        # circular == right-hand circular
        assert polarization in {"linear", "circular"}, "Unknown polarization!"

        # intialize with abstract base class and then
        # add the other attributes
        super().__init__(data, polarization)
        self.essential_states = essential_states
        self.N_trunc = N_trunc
        self.plot = plot
        self.to_dense = to_dense
        self.which_to_dense = self.which_to_dense = (
            set(which_to_dense) if which_to_dense is not None else set()
        )
        self.GS_index = 0
        self.velocitygauge = velocitygauge
        self.allowed_dense: set = {
            "H0",
            "H0_energy",
            "H0_photonnumber",
            "V",
            "V_norm",
            "H",
        }  # can be adjusted in the future

        # check whether the energy basis is big enough
        # for N_trunc-photon absorption. assumes absorption
        # from ground state.
        self._is_my_basis_big_enough()

        # if matrices are to be converted to dense, we must know which
        if to_dense:
            assert which_to_dense is not None, "Don't know what to convert to dense!"
            self._validate_dense_conversion()

        if H_eff_scan:
            self.to_dense = True
            self.which_to_dense = set()
            self.which_to_dense.add("H0_energy")
            self.which_to_dense.add("H0_photonnumber")
            self.which_to_dense.add("V_norm")
            self._validate_dense_conversion()

        # Will be built later
        self.dipole_allowed_combinations: Optional[
            List[Tuple[int, Tuple[int, int, int]]]
        ] = None

        # Immediately build the atom-photon state basis!
        basis_builder = AtomPhotonBasisConstructor(
            essential_states=self.essential_states,
            N_trunc=self.N_trunc,
            polarization=self.polarization,
            plot=self.plot,
        )
        basis_builder.get_basis(self.data.Edict)
        self.floquetbasis: List[Tuple[int, int, int]] = basis_builder.CB
        self.dim: int = basis_builder.dim
        self.P_list: List[int] = basis_builder.P_list
        self.Q_list: List[int] = basis_builder.Q_list
        self.Q_lists: List[List[int]] = basis_builder.Q_lists
        self.WE_p: Optional[dict] = basis_builder.WE_p
        self.WE_m: Optional[dict] = basis_builder.WE_m

        # Will be necessary for effective Hamiltonian calculations
        self.H0_dense: Optional[np.ndarray] = None
        self.H0_energy_dense: Optional[np.ndarray] = None
        self.H0_photonnumber_dense: Optional[np.ndarray] = None
        self.V_norm_dense: Optional[np.ndarray] = None
        self.V_dense: Optional[np.ndarray] = None
        self.hamiltonian_dense: Optional[np.ndarray] = None

    def _is_my_basis_big_enough(self):
        assert self.polarization in {"linear", "circular"}
        E_max = np.max(self.data.Edict[0])  # angular momentum should not matter
        if self.polarization == "linear":
            sign = -1
        else:
            sign = 1

        critical_essential_state_index = np.argmax(
            [sign * x[2] for x in self.essential_states]
        )

        critical_essential_state = self.essential_states[critical_essential_state_index]

        crit_n = critical_essential_state[0]
        crit_l = critical_essential_state[1]
        crit_photon = sign * critical_essential_state[2]

        omega_approx = self.data.Edict[crit_l][crit_n] / crit_photon

        assert np.real(omega_approx) > 0
        crit_E = self.data.Edict[crit_l][crit_n] + self.N_trunc * omega_approx

        if np.real(crit_E) > np.real(E_max):
            warnings.warn(
                "The basis is too small to handle "
                f"{self.N_trunc}-photon absorption from the excited state!"
            )

    def _validate_dense_conversion(self):
        invalid = self.which_to_dense - self.allowed_dense
        if invalid:
            allowed_str = allowed_str = ", ".join(
                f'"{key}"' for key in sorted(self.allowed_dense)
            )
            raise ValueError(
                f"Invalid entries in 'which_to_dense': {invalid}. Allowed entries are {allowed_str}."
            )

    def _convert_dense_matrix_to_sparse(
        self, dense_matrix: np.ndarray
    ) -> sc.sparse.spmatrix:

        H_lists = [self.P_list] + self.Q_lists
        Olist = []

        Dlist = []
        Olist = []

        for n in range(len(H_lists)):
            Qn = H_lists[n]
            QnQn = np.ix_(Qn, Qn)
            Dlist.append(dense_matrix[QnQn])

        for n in range(len(H_lists) - 1):
            Qn = H_lists[n]
            Qnp1 = H_lists[n + 1]
            QnQnp1 = np.ix_(Qn, Qnp1)
            Olist.append(dense_matrix[QnQnp1])

        n_blocks = len(Dlist)

        blocks = [[None for _ in range(n_blocks)] for _ in range(n_blocks)]

        for i in range(n_blocks):
            blocks[i][i] = sc.sparse.csc_matrix(Dlist[i])

        for i in range(n_blocks - 1):
            blocks[i][i + 1] = sc.sparse.csc_matrix(Olist[i])
            blocks[i + 1][i] = sc.sparse.csc_matrix(Olist[i].T)

        return sc.sparse.bmat(blocks, format="csc")

    def _filter_combinations(self) -> None:

        indices = list(range(self.dim))
        looparray = zip(indices, self.floquetbasis)

        dipole_allowed_combinations = []

        for (i, (n1, l1, k1)), (j, (n2, l2, k2)) in itertools.product(
            looparray, repeat=2
        ):
            if abs(l1 - l2) == 1 and abs(k1 - k2) == 1:
                dipole_allowed_combinations.append(
                    ((i, (n1, l1, k1)), (j, (n2, l2, k2)))
                )

        self.dipole_allowed_combinations = dipole_allowed_combinations

    def build_partial_floquet(self) -> None:
        self._filter_combinations()
        self.build_H0_energy(tdict=None)
        self.build_H0_photonnumber(tdict=None)
        self.build_Vnorm(tdict=None)

    def _build_dense_floquet_from_partial_dense_floquet(
        self, omega: float, E_0: float
    ) -> None:
        if not self.to_dense:
            raise ValueError(
                "You have to pass 'to_dense = True' when calling EigenBasisFloquetBuilder! Alternatively, set 'H_eff_scan = True'."
            )
        elif (
            self.H0_energy_dense is None
            or self.H0_photonnumber_dense is None
            or self.V_norm_dense is None
        ):
            raise ValueError(
                f"First calculate {self.__class__.__name__}.build_partial_floquet()!"
            )
        else:
            self.H0_dense = np.diag(
                np.diag(self.H0_energy_dense)
                + omega * np.diag(self.H0_photonnumber_dense)
            )  # both are diagonal matrices
            if self.polarization == "linear":
                self.V_dense = 0.5 * E_0 * self.V_norm_dense
                if self.velocitygauge:
                    self.V_dense = self.V_dense + (E_0**2/4) * np.eye(self.V_dense.shape[0], dtype=np.complex128)
            else:
                self.V_dense = (E_0 / np.sqrt(2)) * self.V_norm_dense
                if self.velocitygauge:
                    self.V_dense = self.V_dense + (E_0**2/4) * np.eye(self.V_dense.shape[0], dtype=np.complex128)
            self.hamiltonian_dense = self.H0_dense + self.V_dense
            #if self.velocitygauge: # add ponderomotive potential
            #    self.hamiltonian_dense = self.hamiltonian_dense + (E_0**2/4) * np.eye(self.hamiltonian_dense.shape[0], dtype=np.complex128)

    def prepare_for_effective_Hamiltonian(self, omega: float, E_0: float) -> None:
        """Convenience wrapper."""
        self._build_dense_floquet_from_partial_dense_floquet(omega, E_0)

    def build_H0(self, omega: float) -> None:
        if (self.H0_energy is None) or (self.H0_photonnumber is None):
            raise ValueError("Need to build H0_energy and H0_photonnumber first.")

        self.H0 = self.H0_energy + omega * self.H0_photonnumber

        if self.to_dense:
            if "H0" in self.which_to_dense:
                self.H0_dense = self.H0.toarray()

    def build_full_from_partial_floquet(self, omega: float, E_0: float) -> None:
        if (
            (self.H0_energy is None)
            or (self.H0_photonnumber is None)
            or (self.V_norm is None)
        ):
            raise ValueError(
                "Need to build H0_energy, H0_photonnumber, and V_norm first."
            )

        self.build_H0(omega)

        if self.polarization == "linear":
            self.V = (0.5 * E_0) * self.V_norm
            if self.velocitygauge: # add ponderomotive potential
                self.V = self.V + (E_0**2/4) * sc.sparse.diags(
                    [1], [0], shape=self.V.shape, format='csc'
                    )
            self.hamiltonian = self.H0 + self.V
        else:
            self.V = (E_0 / np.sqrt(2)) * self.V_norm
            if self.velocitygauge: # add ponderomotive potential
                self.V = self.V + (E_0**2/4) * sc.sparse.diags(
                    [1], [0], shape=self.V.shape, format='csc'
                    )
            self.hamiltonian = self.H0 + self.V

        

        if self.to_dense:
            if "V" in self.which_to_dense:
                self.V_dense = self.V.toarray()
            if "H" in self.which_to_dense:
                self.hamiltonian_dense = self.hamiltonian.toarray()

    def build_H0_energy(self, tdict=None) -> None:

        H0_energy_1D = np.array(
            [self.data.Edict[l][n] for (n, l, _) in self.floquetbasis]
        )
        H0_energy_sparse = sc.sparse.diags(
            H0_energy_1D, 0, format="csc", dtype=np.complex128
        )
        self.H0_energy = H0_energy_sparse

        if self.to_dense:
            if "H0_energy" in self.which_to_dense:
                self.H0_energy_dense = np.diag(H0_energy_1D)

    def build_H0_photonnumber(self, tdict=None) -> None:

        if self.polarization == "linear":
            sign = 1
        else:  # in RHC this is correct
            sign = -1

        H0_photonnumber_1D = np.array(
            [sign * k_or_m for (_, _, k_or_m) in self.floquetbasis]
        )

        H0_photonnumber_sparse = sc.sparse.diags(
            H0_photonnumber_1D, 0, format="csc", dtype=np.complex128
        )
        self.H0_photonnumber = H0_photonnumber_sparse

        if self.to_dense:
            if "H0_photonnumber" in self.which_to_dense:
                self.H0_photonnumber_dense = np.diag(H0_photonnumber_1D)

    def build_Vnorm(self, tdict=None) -> None:

        if self.dipole_allowed_combinations is None:
            raise ValueError("EigenBasis requires dipole_allowed_combinations.")

        V_norm_dense = np.zeros((self.dim, self.dim), dtype=np.complex128)

        if self.polarization == "linear":
            for (i, (n1, l1, k1)), (
                j,
                (n2, l2, k2),
            ) in self.dipole_allowed_combinations:
                V_norm_dense[i, j] = self.data.Zdict[(l1, l2)][n1, n2]
        else:
            if not self.velocitygauge:
                for (i, (n1, l1, k1)), (
                    j,
                    (n2, l2, k2),
                ) in self.dipole_allowed_combinations:
                    xmat = zmat_to_xmat_circ(
                        self.data.Zdict[(l1, l2)][n1, n2],
                        l1,
                        l2,
                        k1,
                        k2,
                        self.WE_p,
                        self.WE_m,
                    )
                    V_norm_dense[i, j] = xmat
            else:
                for (i, (n1, l1, k1)), (
                    j,
                    (n2, l2, k2),
                ) in self.dipole_allowed_combinations:
                    xmat = zmat_to_xmat_circ(
                        self.data.Zdict[(l1, l2)][n1, n2],
                        l1,
                        l2,
                        k1,
                        k2,
                        self.WE_p,
                        self.WE_m,
                    )
                    if i>j:
                        V_norm_dense[i, j] = 1j*xmat
                    else:
                        V_norm_dense[i, j] = -1j*xmat

        V_norm_sparse = self._convert_dense_matrix_to_sparse(V_norm_dense)
        self.V_norm = V_norm_sparse

        if self.to_dense:
            if "V_norm" in self.which_to_dense:
                self.V_norm_dense = V_norm_dense

    def Q_index_from_tuple(self, state_tuple):
        return self.floquetbasis.index(state_tuple) - len(self.essential_states)

    # def _general_Delta(self, n: int, l: int, k_or_m: int, omega) -> complex:
    #    energ = self.data.Edict[l]
    #    if self.polarization == "linear":
    #        return energ[n] + k_or_m * omega
    #    else:  # in RHC this is correct
    #        return energ[n] - k_or_m * omega
