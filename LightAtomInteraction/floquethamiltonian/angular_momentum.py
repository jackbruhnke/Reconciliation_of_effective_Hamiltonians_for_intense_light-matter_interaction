import numpy as np
from sympy import S
from sympy.physics.wigner import wigner_3j
from typing import List, Tuple

"""
The following functions are all related to
Wigner-Eckart shenanigans in which the ZMAT
is converted to an XMAT with pre-computed
3j-symbols.
"""


def wigner_3j_k1(j1, m1, j2, m2, q):  # chatgpt
    """
    Compute the Wigner 3j symbol:
        ⟨j1 m1; j2 m2 | 1 q⟩ = (-1)^(j1 - j2 + q) * √(2*1 + 1) * ( j1 j2 1 ; m1 m2 -q )

    Parameters:
        j1, m1: float or int
        j2, m2: float or int
        q: int (-1, 0, 1), component of rank-1 spherical tensor

    Returns:
        Value of the Wigner 3j symbol (j1 j2 1 ; m1 m2 -q)
    """
    # Convert to sympy rational if needed
    j1, m1, j2, m2, q = map(S, (j1, m1, j2, m2, q))
    return wigner_3j(j1, S(1), j2, -m1, q, m2).evalf()


def wigner_3j_bottomzero_upperconstrained(j):  # chatgpt
    """
    Computes:
        ( j+1  1  j )
        (  0   0  0 )

    Only valid when j is integer or half-integer >= 0.
    """
    j = int(j)
    sign = (-1) ** (j + 1)
    numerator = j + 1
    denominator = (2 * j + 1) * (2 * j + 3)
    return sign * np.sqrt(numerator / denominator)


def zmat_to_xmat_circ(zmat, l1, l2, m1out, m2out, WE_plus_dict, WE_minus_dict):
    if l1 < l2:
        l = l1
    elif l1 > l2:
        l = l2
    redmat = (wigner_3j_bottomzero_upperconstrained(l) * (-1) ** (l1)) ** (-1) * zmat

    pluscheck = -m1out + m2out + 1
    minuscheck = -m1out + m2out - 1

    if pluscheck == 0:
        WE = WE_plus_dict[l1, l2, m1out, m2out]
        return -((-1) ** (l1 - m1out) * redmat * WE) / np.sqrt(2)
    elif minuscheck == 0:
        WE = WE_minus_dict[l1, l2, m1out, m2out]
        return ((-1) ** (l1 - m1out) * redmat * WE) / np.sqrt(2)
    else:
        raise ValueError(
            f"Expected pluscheck or minuscheck to be zero. The transition is not allowed."
        )


def create_WE_dict(
    UB: List[List[Tuple[int, int]]], essential_states: List[Tuple[int, int, int]]
) -> Tuple[dict, dict]:

    lk_first = [[(x[1], x[2]) for x in essential_states]]
    lk = lk_first + UB

    l_stored = 0
    for lk_list in lk:
        for l, _ in lk_list:
            if l > l_stored:
                l_stored = l

    lmax = l_stored

    WE_plus_dict = dict()
    WE_minus_dict = dict()

    for l1 in range(lmax + 1):
        for l2 in range(lmax + 1):
            if abs(l1 - l2) == 1:
                for m1 in range(-l1, l1 + 1):
                    for m2 in range(-l2, l2 + 1):
                        if abs(m1 - m2) == 1:
                            WE_plus_dict[l1, l2, m1, m2] = float(
                                wigner_3j_k1(l1, m1, l2, m2, 1)
                            )
                            WE_minus_dict[l1, l2, m1, m2] = float(
                                wigner_3j_k1(l1, m1, l2, m2, -1)
                            )

    return (WE_plus_dict, WE_minus_dict)
