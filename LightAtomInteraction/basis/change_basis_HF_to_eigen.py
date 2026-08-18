from ..data.import_data_HF import AtomicDataHF
from ..data.import_data_eigen import AtomicDataEigen
from typing import Tuple
import numpy as np
import scipy as sc


def diagonalize_field_free(
    data: AtomicDataHF,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Diagonalizes the field-free Hamiltonian.

    Args:
        data (AtomicDataHF object): Contains all the data in
            the Hartree-Fock basis

    Returns:
        AtomicDataEigen object
    """

    C_dense = data.CMAT.toarray()
    H0_dense = C_dense + np.diag(data.energies)
    N = H0_dense.shape[0]

    # Diagonalize without the GS
    val, lvec, rvec = sc.linalg.eig(H0_dense[1:, 1:], left=True, right=True)

    # Sort by ascending eigenvalues
    perm = np.argsort(val)
    val_sort = val[perm]
    rvec_sort = rvec[:, perm]
    lvec_sort = lvec[:, perm]

    # Normalize the rvec and then recalculate lvec
    norm = np.sum(np.conj(lvec_sort) * rvec_sort, axis=0)
    rvec_sort = rvec_sort / np.sqrt(norm)
    lvec_sort = sc.linalg.inv(rvec_sort.conj().T)

    # Reinclude the GS
    val = np.zeros(N, dtype=np.complex128)
    rvec = np.zeros((N, N), dtype=np.complex128)
    lvec = np.zeros((N, N), dtype=np.complex128)

    rvec[0, 0] = 1.0 + 0.0j
    lvec[0, 0] = 1.0 + 0.0j
    val[1:] = val_sort
    rvec[1:, 1:] = rvec_sort
    lvec[1:, 1:] = lvec_sort

    return (val, rvec, lvec)


def transform_atomic_data(
    data: AtomicDataHF,
    transform: Tuple[np.ndarray, np.ndarray, np.ndarray],
    n_max: int = -1,
    velocitygauge: bool = False
) -> "AtomicDataEigen":
    """Return a new AtomicDataEigen object in the new basis for linear polarization.

    Args:
        data (AtomicDataHF object): Contains all the data in
            the Hartree-Fock basis
        transform (Tuple[np.ndarray, np.ndarray, np.ndarray]):
            Contanis the transformation matrices and eigenvalues

    Returns:
        AtomicDataEigen object

    Raises:
        ValueError if ZMAT is None (implies that one tries to do circular polarization)
    """

    val, rvec, lvec = transform

    if data.ZMAT is None:
        raise ValueError(
            "ZMAT must be provided but is None."
            "This function does not work for circular polarization (XMAT)."
        )

    Z = data.ZMAT.toarray()
    l_array = data.l_list

    Z_eigen = lvec.conj().T @ Z @ rvec
    if not velocitygauge:
        Z_eigen = 0.5 * (Z_eigen + Z_eigen.T)

    l_eigen = lvec.conj().T @ np.diag(l_array) @ rvec
    l_eigen = np.rint(np.real(np.diag(l_eigen))).astype(np.int8)

    Edict, Zdict = AtomicDataEigen.build_dictionaries(val, l_eigen, Z_eigen)

    # perform truncation
    for n in range(len(Edict)):
        Edict[n] = Edict[n][:n_max]

    return AtomicDataEigen(Edict=Edict, Zdict=Zdict)


def transform_HF_to_Eigen(data: AtomicDataHF, n_max: int = -1, velocitygauge: bool = False) -> AtomicDataEigen:
    """Wrapper for diagonalize_field_free() and transform_atomic_data()

    Args:
        data (AtomicDataHF object): Contains all the data in
            the Hartree-Fock basis

    Returns:
        AtomicDataEigen object
    """
    transform = diagonalize_field_free(data)
    return transform_atomic_data(data, transform, n_max=n_max, velocitygauge=velocitygauge)
