from typing import List, Tuple, Optional
from .builder_base import FloquetBuilderBase
from ..data.import_data_HF import AtomicDataHF
import numpy as np
import scipy as sc


class HartreeFockBasisFloquetBuilder(FloquetBuilderBase):
    def __init__(
        self,
        data: AtomicDataHF,
        polarization: str,
        photonnumbers: Tuple[int, int] = (-4, 2),
        velocitygauge: bool = False
    ):

        assert polarization in {"linear", "circular"}

        super().__init__(data, polarization)
        self.dim: int = len(data.energies)
        self.Nmin = photonnumbers[0]
        self.Nmax = photonnumbers[1]
        self.velocitygauge = velocitygauge
        if self.velocitygauge:
            print('This is highly experimental. E_0 is replaced by A_0 and XMAT by YMAT, which is implicitly expected to be passed as PYMAT.')

        self.N_ar: Optional[List[int]] = None
        self.N_num: Optional[int] = None

        if polarization == "linear":
            N_ar = list(range(photonnumbers[0], photonnumbers[1] + 1))
            self.N_ar: List[int] = N_ar
            self.N_num: int = len(N_ar)

    def _split_into_gerade_and_ungerade(self):
        if self.polarization == "circular":
            raise ValueError(
                "This function should only" "be used with linear polarization."
            )

        even_indices = np.where(self.data.l_list % 2 == 0)[0]
        odd_indices = np.where(self.data.l_list % 2 != 0)[0]

        CMAT_g = self.data.CMAT[even_indices, :][:, even_indices]
        CMAT_u = self.data.CMAT[odd_indices, :][:, odd_indices]
        ZMAT_gu = self.data.ZMAT[even_indices, :][:, odd_indices]
        ZMAT_ug = self.data.ZMAT[odd_indices, :][:, even_indices]
        Elist_g = self.data.energies[self.data.l_list % 2 == 0]
        Elist_u = self.data.energies[self.data.l_list % 2 != 0]
        l_list_g = self.data.l_list[self.data.l_list % 2 == 0]
        l_list_u = self.data.l_list[self.data.l_list % 2 != 0]

        ones_g = np.ones(len(Elist_g), dtype=np.complex128)
        ones_u = np.ones(len(Elist_u), dtype=np.complex128)
        EMAT_g = sc.sparse.diags(Elist_g, 0, format="csc")
        EMAT_u = sc.sparse.diags(Elist_u, 0, format="csc")
        onemat_g = sc.sparse.diags(ones_g, 0, format="csc")
        onemat_u = sc.sparse.diags(ones_u, 0, format="csc")

        tempdict = dict(
            {
                "CMAT_g": CMAT_g,
                "CMAT_u": CMAT_u,
                "ZMAT_gu": ZMAT_gu,
                "ZMAT_ug": ZMAT_ug,
                "EMAT_g": EMAT_g,
                "EMAT_u": EMAT_u,
                "l_list_g": l_list_g,
                "l_list_u": l_list_u,
                "onemat_g": onemat_g,
                "onemat_u": onemat_u,
            }
        )

        return tempdict

    def build_partial_floquet(self) -> None:
        if self.polarization == "linear":
            tdict = self._split_into_gerade_and_ungerade()
        else:
            tdict = None
        self.build_H0_energy(tdict=tdict)
        self.build_H0_photonnumber(tdict=tdict)
        self.build_Vnorm(tdict=tdict)

    def build_H0(self, omega: float) -> None:
        if (self.H0_energy is None) or (self.H0_photonnumber is None):
            raise ValueError("Need to build H0_energy and H0_photonnumber first.")

        self.H0 = self.H0_energy + omega * self.H0_photonnumber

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
        else:
            self.V = (E_0 / np.sqrt(2)) * self.V_norm
            
        if self.velocitygauge:
            self.V = self.V + (E_0**2/4) * sc.sparse.diags(
                [1], [0], shape=self.V.shape, format='csc'
                )

        self.hamiltonian = self.H0 + self.V

    def build_H0_energy(self, tdict=None) -> None:
        if self.polarization == "linear":
            if tdict is None:
                raise ValueError("Need temporary dictionary as argument.")

            H0_E_blocks = [[None for _ in range(self.N_num)] for _ in range(self.N_num)]
            GS_index = 0

            geradematrix = tdict["CMAT_g"] + tdict["EMAT_g"]
            ungeradematrix = tdict["CMAT_u"] + tdict["EMAT_u"]

            for i, n in enumerate(self.N_ar):
                if n % 2 == 0:  # even photon = gerade states
                    H0_E_blocks[i][i] = geradematrix
                    if n < 0:
                        GS_index += geradematrix.shape[0]
                else:  # odd photon = ungerade states
                    H0_E_blocks[i][i] = ungeradematrix
                    if n < 0:
                        GS_index += ungeradematrix.shape[0]

            self.GS_index = GS_index
            self.H0_energy = sc.sparse.bmat(H0_E_blocks, format="csc")

        else:  # in RHC this is correct
            self.GS_index = 0
            EMAT = sc.sparse.diags(
                self.data.energies, 0, format="csc", dtype=np.complex128
            )

            self.H0_energy = self.data.CMAT + EMAT

    def build_H0_photonnumber(self, tdict=None) -> None:
        if self.polarization == "linear":
            if tdict is None:
                raise ValueError("Need temporary dictionary as argument.")

            H0_N_blocks = [[None for _ in range(self.N_num)] for _ in range(self.N_num)]

            for i, n in enumerate(self.N_ar):
                if n % 2 == 0:  # even photon = gerade states
                    H0_N_blocks[i][i] = n * tdict["onemat_g"]
                else:  # odd photon = ungerade states
                    H0_N_blocks[i][i] = n * tdict["onemat_u"]

            self.H0_photonnumber = sc.sparse.bmat(H0_N_blocks, format="csc")
        else:  # in RHC this is correct
            self.H0_photonnumber = -sc.sparse.diags(
                self.data.m_list, 0, format="csc", dtype=np.complex128
            )

    def build_Vnorm(self, tdict=None) -> None:
        if self.polarization == "linear":
            if tdict is None:
                raise ValueError("Need temporary dictionary as argument.")

            V_blocks = [[None for _ in range(self.N_num)] for _ in range(self.N_num)]

            for i, n in enumerate(self.N_ar[:-1]):
                if n % 2 == 0:  # even photon = gerade states
                    V_blocks[i][i + 1] = tdict["ZMAT_gu"]
                    V_blocks[i + 1][i] = tdict["ZMAT_ug"]
                else:  # odd photon = ungerade states
                    V_blocks[i][i + 1] = tdict["ZMAT_ug"]
                    V_blocks[i + 1][i] = tdict["ZMAT_gu"]

            self.V_norm = sc.sparse.bmat(V_blocks, format="csc")
        else:  # in RHC this is correct
            if self.velocitygauge:
                self.V_norm = self.data.YMAT
            else:
                self.V_norm = self.data.XMAT
