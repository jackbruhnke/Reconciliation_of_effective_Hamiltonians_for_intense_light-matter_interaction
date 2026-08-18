from typing import Tuple, Optional
from dataclasses import dataclass
import numpy as np


@dataclass
class AtomicDataEigen:
    """Imports and stores atomic data in the atomic eigenbasis.

    By reading text files, we import atomic data in
    dictionaries and store them. The atomic data is in the
    atomic eigenbasis. We always import the z dipole matrix,
    and not the x dipole matrix.

    Attributes:
        Edict (dict): Contains the energies of atomic eigenstates
        Zdict (dict): Contains the z dipole matrix elements of atomic eigenstates
    """

    Edict: dict
    Zdict: dict

    @staticmethod
    def import_E_and_l(folderpath: str) -> Tuple[np.ndarray, np.ndarray]:
        """Import eigenenergies and angular momentum quantum numbers as 1D arrays.

        Args:
            folderpath (str): The path to the folder

        Returns:
            E (np.ndarray): Contains eigenenergies in 1D array
            l_list (np.ndarray): Contains angular momentum quantum numbers
                in 1D array
        """
        energ_real = np.loadtxt(f"{folderpath}/E_eigen_real.out")  # 1D array with all l
        energ_imag = np.loadtxt(f"{folderpath}/E_eigen_imag.out")  # 1D array with all l

        E = np.empty(energ_real.shape, dtype=np.complex128)
        E = energ_real + 1j * energ_imag  # 1D array of all complex energies

        l_list = np.loadtxt(
            f"{folderpath}/l_quantumnumber.out", dtype=np.int8
        )  # 1D array

        return (E, l_list)

    @staticmethod
    def import_Z(folderpath: str) -> np.ndarray:
        """Import z dipole matrix elements from text file.

        Args:
            folderpath (str): The path to the folder

        Returns:
            Z (np.ndarray): Contains z dipole matrix in 2D array
        """
        array_real = np.loadtxt(
            f"{folderpath}/zmat_eigen_real.out"
        )  # 1D array to be re-shaped
        array_imag = np.loadtxt(
            f"{folderpath}/zmat_eigen_imag.out"
        )  # 1D array to be re-shaped

        length = array_real.size

        dimension = int(
            np.sqrt(length)
        )  # looks ugly, but length is by definition a square-number

        Zmat_real = np.reshape(array_real, (dimension, dimension))
        Zmat_imag = np.reshape(array_imag, (dimension, dimension))

        Z = np.empty(Zmat_real.shape, dtype=np.complex128)
        Z = Zmat_real + 1j * Zmat_imag  # full dipole matrix
        Z = 0.5 * (Z + Z.T)

        return Z

    @staticmethod
    def build_dictionaries(
        E: np.ndarray, l_list: np.ndarray, Z: np.ndarray, n_max: int = -1, SAE_atom: Optional[str] = None
    ) -> Tuple[dict, dict]:
        """Builds the dictionaries that contain the atomic data.

        Args:
            E (np.ndarray): Contains eigenenergies in 1D array
            l_list (np.ndarray): Contains angular momentum quantum numbers
                in 1D array
            Z (np.ndarray): Contains z dipole matrix in 2D array
            n_max (int): Used for truncating the high-energy eigenstates. Default
                is -1, i.e. no truncation.

        Returns:
            Edict (dict): Contains the energies of atomic eigenstates
            Zdict (dict): Contains the z dipole matrix elements of atomic eigenstates
        """

        assert SAE_atom in {None, "K", "Rb"}

        l_max = np.max(l_list)

        Edict = dict()
        Zdict = dict()

        for l in range(l_max):

            index_list_l = []
            index_list_lp1 = []

            for n in range(len(l_list)):
                if l_list[n] == l:
                    index_list_l.append(n)
                if l_list[n] == l + 1:
                    index_list_lp1.append(n)

            new_energ = np.zeros(len(index_list_l) + l + 1, dtype=np.complex128)
            new_energ[l + 1 :] = E[np.ix_(index_list_l)]
            Edict[l] = new_energ

            dplength_l = len(index_list_l) + l + 1
            dplength_lp1 = len(index_list_lp1) + l + 2
            new_dipole = np.zeros((dplength_l, dplength_lp1), dtype=np.complex128)
            new_dipole_T = np.zeros((dplength_lp1, dplength_l), dtype=np.complex128)

            new_dipole[l + 1 :, l + 2 :] = Z[np.ix_(index_list_l, index_list_lp1)]
            new_dipole_T[l + 2 :, l + 1 :] = Z[np.ix_(index_list_lp1, index_list_l)]

            Zdict[l, l + 1] = new_dipole
            Zdict[l + 1, l] = new_dipole_T

        for n in range(len(Edict)):
            Edict[n] = Edict[n][:n_max]

        if SAE_atom is not None:
            if SAE_atom == 'K':
                reference = (0,4)
            elif SAE_atom == 'Rb':
                reference = (0,5)
            else:
                raise ValueError(f'Do not know the atom SAE_atom = {SAE_atom}')
            
            reference_energy = np.real(Edict[reference[0]][reference[1]])

            for l in range(l_max):
                Edict[l][:] -= reference_energy

        return (Edict, Zdict)

    @staticmethod
    def from_file(folderpath: str, n_max: int = -1, SAE_atom: Optional[str] = None) -> Tuple[dict, dict]:
        """Imports files and outputs AtomicDataEigen object.

        Args:
            folderpath (str): The path to the folder

        Returns:
            AtomicDataEigen object
        """
        E, l_list = AtomicDataEigen.import_E_and_l(folderpath)
        Z = AtomicDataEigen.import_Z(folderpath)

        Edict, Zdict = AtomicDataEigen.build_dictionaries(E, l_list, Z, n_max=n_max, SAE_atom=SAE_atom)

        return AtomicDataEigen(Edict=Edict, Zdict=Zdict)
