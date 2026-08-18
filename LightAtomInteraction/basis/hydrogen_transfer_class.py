from ..data.import_data_HF import AtomicDataHF
from ..data.import_data_eigen import AtomicDataEigen
from typing import Optional
import numpy as np


def transfer_hydrogen_to_AtomicDataEigen(
    data: AtomicDataHF, n_max: int = -1, SAE_atom: Optional[str] = None
) -> AtomicDataEigen:
    """
    Convert AtomicDataHF to AtomicDataEigen format.
    Reorders energies, angular momentum, and ZMAT in ascending energy.
    """

    Z = data.ZMAT.toarray()  # must be dense

    perm = np.argsort(data.energies)

    # 2. Apply permutation
    E_sorted = data.energies[perm]
    l_sorted = data.l_list[perm]
    Z_sorted = Z[perm][:, perm]

    (Edict, Zdict) = AtomicDataEigen.build_dictionaries(E_sorted, l_sorted, Z_sorted, n_max=n_max, SAE_atom=SAE_atom)

    return AtomicDataEigen(Edict=Edict, Zdict=Zdict)
