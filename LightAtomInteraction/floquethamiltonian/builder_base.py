from abc import ABC, abstractmethod
from ..data.import_data_eigen import AtomicDataEigen
from ..data.import_data_HF import AtomicDataHF
from typing import Union, Optional
import numpy as np
import scipy as sc


class FloquetBuilderBase(ABC):
    """Abstract base class for the Floquet Hamiltonian.

    Attributes:
        data (Union[AtomicDataHF, AtomicDataEigen]): Contains the atomic data
        polarization (str): Either "linear" or "circular"

    """

    def __init__(
        self,
        data: Union[AtomicDataHF, AtomicDataEigen],
        polarization: str,
    ):
        assert polarization in {"linear", "circular"}
        self.polarization = polarization
        self.data = data
        # Attributes common to both subclasses, initialized later
        self.H0_energy: Optional[sc.sparse.spmatrix] = None
        self.H0_photonnumber: Optional[sc.sparse.spmatrix] = None
        self.H0: Optional[sc.sparse.spmatrix] = None
        self.V_norm: Optional[sc.sparse.spmatrix] = None
        self.V: Optional[sc.sparse.spmatrix] = None
        self.hamiltonian: Optional[sc.sparse.spmatrix] = None
        self.hamiltonian_without_photonnumber: Optional[sc.sparse.spmatrix] = None
        self.GS_index: Optional[int] = None

    def build_floquet(self, omega: float, E_0: float) -> None:
        self.build_partial_floquet()
        self.build_full_from_partial_floquet(omega, E_0)

    @abstractmethod
    def build_partial_floquet(self) -> None:
        pass

    @abstractmethod
    def build_H0_energy(self, tdict: Optional[dict] = None) -> None:
        pass

    @abstractmethod
    def build_H0_photonnumber(self, tdict: Optional[dict] = None) -> None:
        pass

    @abstractmethod
    def build_Vnorm(self, tdict: Optional[dict] = None) -> None:
        pass

    @abstractmethod
    def build_full_from_partial_floquet(self, omega: float, E_0: float) -> None:
        pass

    @abstractmethod
    def build_H0(self, omega: float) -> None:
        pass


# Below is not wrong, but underdeveloped. I leave it out for now.
# def build_H_without_H0_photonnumber(self, E_0: float) -> None:
#    if (self.H0_energy is None) or (self.V_norm is None):
#        raise ValueError("Need to build H0_energy and V_norm first.")

#    if self.polarization == "linear":
#        self.V = (0.5 * E_0) * self.V_norm
#        self.hamiltonian_without_photonnumber = self.H0_energy + self.V
#    else:
#        self.V = (E_0 / np.sqrt(2)) * self.V_norm
#        self.hamiltonian_without_photonnumber = self.H0_energy + self.V
