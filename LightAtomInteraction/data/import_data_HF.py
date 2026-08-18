import struct
from typing import Optional, Union, BinaryIO, List
from dataclasses import dataclass
import numpy as np
import scipy as sc
from warnings import warn


@dataclass
class AtomicDataHF:
    """Imports and stores atomic data in the Hartree-Fock basis.

    By reading Fortran binary files, we import atomic data in
    sparse matrices and store them. The atomic data is in the
    Hartree-Fock (HF) basis. Depending on whether we want to
    proceed with linear or circular polarization, we import
    the ZMAT or XMAT.

    Attributes:
        energies (np.ndarray): Contains the energies of HF states
        ZMAT (sc.sparse.spmatrix or None): Contains the z dipole matrix
        XMAT (sc.sparse.spmatrix or None): Contains the x dipole matrix
        CMAT (sc.sparse.spmatrix): Contains the Coulomb matrix
        l_list (np.ndarray): Contains the angular momentum quantum numbers
        m_list (np.ndarray): Contains the magnetic quantum numbers
    """

    energies: np.ndarray
    ZMAT: Optional[sc.sparse.spmatrix]
    XMAT: Optional[sc.sparse.spmatrix]
    YMAT: Optional[sc.sparse.spmatrix]
    CMAT: sc.sparse.spmatrix
    l_list: np.ndarray
    m_list: np.ndarray

    @staticmethod
    def read_fortran_record(
        f: BinaryIO, dtype: Optional[Union[str, np.dtype]] = None, count: int = -1
    ) -> np.ndarray:
        """Read a fortran binary record.

        Args:
            f (BinaryIO): The binary file
            dtype (str, np.dtype, or None): Datatype of the output
            count (int): How many entries does the binary array have.

        Returns:
            data_bytes (np.ndarray): The data that was read from binary.

        Raises:
            AssertionError: If the record length at the beginning and end do not match.
        """
        # Read the record header (4 bytes)
        reclen_bytes = f.read(4)
        if not reclen_bytes:
            return None  # EOF
        reclen = struct.unpack("i", reclen_bytes)[0]

        # Read the data part
        data_bytes = f.read(reclen)

        # Skip trailing record length marker
        endlen = struct.unpack("i", f.read(4))[0]
        assert reclen == endlen, "Record length mismatch"

        if dtype is not None:
            return np.frombuffer(data_bytes, dtype=dtype, count=count)
        return data_bytes

    @staticmethod
    def read_cisqn_from_binary(folderpath: str) -> dict:
        """Read the cisqn.bin file for gerade and ungerade states in CIS calculation.

        Args:
            folderpath (str): The path to the folder

        Returns:
            cisqn_dict (dict): The data that was read from binary.
        """
        with open(f"{folderpath}/cisqn.bin", "rb") as f:
            # Read the three integers: ncis, NC, Nhole
            ints = AtomicDataHF.read_fortran_record(f, dtype=np.int32, count=3)
            ncis, NC, Nhole = ints

            # Read cisqn: shape (ncis, 5)
            cisqn_pre = AtomicDataHF.read_fortran_record(
                f, dtype=np.int32, count=ncis * 5
            ).reshape((ncis, 5), order="F")
            cisqn = np.zeros((ncis + 1, 5), dtype=np.int32)
            cisqn[1:, :] = cisqn_pre

            # Read Ecis: shape (ncis + 1)
            Ecis = AtomicDataHF.read_fortran_record(
                f, dtype=np.complex128, count=ncis + 1
            )

            # Read Cmap: shape (ncis + 1)
            Cmap = AtomicDataHF.read_fortran_record(f, dtype=np.int32, count=ncis + 1)

            # Read Nch: shape (NC)
            Nch = AtomicDataHF.read_fortran_record(f, dtype=np.int32, count=NC)

            # Read chPtr: shape (NC + 2)
            chPtr = AtomicDataHF.read_fortran_record(f, dtype=np.int32, count=NC + 2)

            # Read holePtr: shape (Nhole + 1)
            holePtr = AtomicDataHF.read_fortran_record(
                f, dtype=np.int32, count=Nhole + 1
            )

        cisqn_dict = {
            "ncis": ncis,
            "NC": NC,
            "cisqn_array": cisqn,
            "Ecis": Ecis,
            "chPtr": chPtr,
        }

        return cisqn_dict

    @staticmethod
    def read_cisqn_from_binary_gerade(folderpath: str, old: bool) -> dict:
        """Read the cisqn.bin file for only gerade states in CIS calculation.

        Args:
            folderpath (str): The path to the folder

        Returns:
            cisqn_dict (dict): The data that was read from binary.
        """
        with open(f"{folderpath}/cisqn.bin", "rb") as f:
            # Read the three integers: ncis, NC, Nhole
            if old:
                ints = AtomicDataHF.read_fortran_record(f, dtype=np.int32, count=2)
                ncis, NC = ints
                Nhole = None
            else:
                ints = AtomicDataHF.read_fortran_record(f, dtype=np.int32, count=3)
                ncis, NC, Nhole = ints

            # Read cisqn: shape (ncis, 4)
            cisqn_pre = AtomicDataHF.read_fortran_record(
                f, dtype=np.int32, count=ncis * 4
            ).reshape((ncis, 4), order="F")
            cisqn = np.zeros((ncis + 1, 5), dtype=np.int32)
            cisqn[1:, :-1] = cisqn_pre

            # Read Ecis: shape (ncis + 1)
            Ecis = AtomicDataHF.read_fortran_record(
                f, dtype=np.complex128, count=ncis + 1
            )

            # Read Cmap: shape (ncis + 1)
            Cmap = AtomicDataHF.read_fortran_record(f, dtype=np.int32, count=ncis + 1)

            # Read Nch: shape (NC)
            Nch = AtomicDataHF.read_fortran_record(f, dtype=np.int32, count=NC)

            if not old:
                # Read chPtr: shape (NC + 2)
                chPtr = AtomicDataHF.read_fortran_record(f, dtype=np.int32, count=NC + 2)

                # Read holePtr: shape (Nhole + 1)
                holePtr = AtomicDataHF.read_fortran_record(
                    f, dtype=np.int32, count=Nhole + 1
                )
            else:
                chPtr = None
                holePtr = None

        cisqn_dict = {
            "ncis": ncis,
            "NC": NC,
            "cisqn_array": cisqn,
            "Ecis": Ecis,
            "chPtr": chPtr,
        }

        return cisqn_dict

    @staticmethod
    def read_sparse_blocks(filename: str, NC: int) -> List[List[sc.sparse.spmatrix]]:
        """Read a [?]MAT.bin file.

        Args:
            folderpath (str): The path to the folder

        Returns:
            blocks (List[List[sc.sparse.spmatrix]]): The [?]MAT stored in blocks.
        """
        blocks = [[None for _ in range(NC + 1)] for _ in range(NC + 1)]
        #print('changed stuff')
        with open(filename, "rb") as f:
            for jd in range(NC + 1):
                for jc in range(NC + 1):
                    # Read metadata: v, h, yn
                    data = AtomicDataHF.read_fortran_record(f)
                    v, h, yn_int = struct.unpack("iii", data[:12])

                    # Assuming logical is stored as 1-byte boolean (most compilers do)
                    #yn = struct.unpack("?", data[8:9]) 
                    yn = bool(yn_int)

                    if yn:
                        # Read the next record: complex128 (v × h)
                        cdata = AtomicDataHF.read_fortran_record(f)
                        mat = np.frombuffer(
                            cdata, dtype=np.complex128, count=v * h
                        )
                        mat = mat.copy()  # Ensure the array owns its data
                        mat = mat.reshape((v, h), order="F")
                        
                        #print(np.max(mat))
                        blocks[jd][jc] = sc.sparse.csc_matrix(mat.T)
                    else:
                        blocks[jd][jc] = None
        return blocks

    @staticmethod
    def from_file_circular(
        folderpath: str, l_max: Optional[int] = None, velocitygauge: bool = False
    ) -> "AtomicDataHF":
        """Read binary files and build an AtomicDataHF object.

        Args:
            folderpath (str): The path to the folder

        Returns:
            AtomicDataHF object with ZMAT being None
        """

        cisqn_dict = AtomicDataHF.read_cisqn_from_binary(folderpath)
        NC = cisqn_dict["NC"]
        xBlock = AtomicDataHF.read_sparse_blocks(f"{folderpath}/xBlock.bin", NC)
        yBlock = AtomicDataHF.read_sparse_blocks(f"{folderpath}/yBlock.bin", NC)
        cBlock = AtomicDataHF.read_sparse_blocks(f"{folderpath}/cBlock.bin", NC)


        l_array = cisqn_dict["cisqn_array"][:, 1]
        m_array = cisqn_dict["cisqn_array"][:, 4]
        chPtr = cisqn_dict["chPtr"]
        Ecis = cisqn_dict["Ecis"]

        if l_max is None:
            l_max = np.max(l_array)

        if l_max > np.max(l_array):
            l_max = np.max(l_array)
            warn(
                f"Your chosen l_max is larger than the basis supports. New l_max = {l_max}."
            )

        # Delete all blocks which cannot be reached from
        # the GS due to dipole selection rules (m += 1/-1)

        blocks_indices_short = []
        blocks_numbers = []

        l_array_short = []
        m_array_short = []
        Ecis_array_short = []

        tosubtract = 0

        for i, index in enumerate(chPtr[:-1]):
            if l_array[index] <= l_max:
                if np.abs(l_array[index] - m_array[index]) % 2 == 0:
                    blocks_indices_short.append(index - tosubtract)
                    blocks_numbers.append(i)
                else:
                    tosubtract += index - chPtr[:-1][i - 1]

        for i in range(len(l_array)):
            if l_array[i] <= l_max:
                if np.abs(l_array[i] - m_array[i]) % 2 == 0:
                    Ecis_array_short.append(Ecis[i])
                    l_array_short.append(l_array[i])
                    m_array_short.append(m_array[i])

        Ecis_array_short = np.array(Ecis_array_short)
        l_array_short = np.array(l_array_short)
        m_array_short = np.array(m_array_short)

        cBlock_short = [
            [None for _ in range(len(blocks_indices_short))]
            for _ in range(len(blocks_indices_short))
        ]
        xBlock_short = [
            [None for _ in range(len(blocks_indices_short))]
            for _ in range(len(blocks_indices_short))
        ]
        yBlock_short = [
            [None for _ in range(len(blocks_indices_short))]
            for _ in range(len(blocks_indices_short))
        ]

        for l, i in enumerate(blocks_numbers):
            for k, j in enumerate(blocks_numbers):
                xBlock_short[l][k] = xBlock[i][j]
                yBlock_short[l][k] = yBlock[i][j]
                cBlock_short[l][k] = cBlock[i][j]



        cBlock_short[0][0] = sc.sparse.csc_matrix(np.array([[0.0j]]))

        C = sc.sparse.bmat(cBlock_short, format="csc")
        X = sc.sparse.bmat(xBlock_short, format="csc")
        Y = sc.sparse.bmat(yBlock_short, format="csc")

        # Enforce complex-symmetry
        if velocitygauge:
            Y = 0.5 * (Y + Y.T)
        else:
            C = 0.5 * (C + C.T)
            X = 0.5 * (X + X.T)
        


        # if CMAT dimension is 1, we are in hydrogen!
        if C.shape[0] == 1:
            C = sc.sparse.csc_matrix(X.shape)

        return AtomicDataHF(
            energies=Ecis_array_short,
            ZMAT=None,
            XMAT=X,
            YMAT=Y,
            CMAT=C,
            l_list=l_array_short,
            m_list=m_array_short,
        )

    @staticmethod
    def from_file_linear(folderpath: str, old: bool = False, velocitygauge: bool = False) -> "AtomicDataHF":
        """Read binary files and build an AtomicDataHF object.

        Args:
            folderpath (str): The path to the folder

        Returns:
            AtomicDataHF object with XMAT being None
        """

        cisqn_dict = AtomicDataHF.read_cisqn_from_binary_gerade(folderpath, old)
        NC = cisqn_dict["NC"]
        zBlock = AtomicDataHF.read_sparse_blocks(f"{folderpath}/zBlock.bin", NC)
        cBlock = AtomicDataHF.read_sparse_blocks(f"{folderpath}/cBlock.bin", NC)
        cBlock[0][0] = sc.sparse.csc_matrix(np.array([[0.0j]]))

        l_array = cisqn_dict["cisqn_array"][:, 1]
        m_array = cisqn_dict["cisqn_array"][:, 4]
        Ecis = cisqn_dict["Ecis"]

        C = sc.sparse.bmat(cBlock, format="csc")
        Z = sc.sparse.bmat(zBlock, format="csc")

        # Enforce complex-symmetry
        if not velocitygauge:
            C = 0.5 * (C + C.T)
            Z = 0.5 * (Z + Z.T)

        # if CMAT dimension is 1, we are in hydrogen!
        if C.shape[0] == 1:
            C = sc.sparse.csc_matrix(Z.shape)

        return AtomicDataHF(
            energies=Ecis, ZMAT=Z, XMAT=None, YMAT = None, CMAT=C, l_list=l_array, m_list=m_array
        )
