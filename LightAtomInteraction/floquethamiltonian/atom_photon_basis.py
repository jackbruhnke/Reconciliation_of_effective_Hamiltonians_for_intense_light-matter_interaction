import numpy as np
from typing import List, Tuple, Optional
from .angular_momentum import create_WE_dict
import matplotlib.pyplot as plt


class AtomPhotonBasisConstructor:
    def __init__(
        self,
        essential_states: List[Tuple[int, int, int]],
        N_trunc: int,
        polarization: str,
        plot: bool,
    ):
        assert polarization in {"linear", "circular"}

        self.essential_states = essential_states
        self.N_trunc = N_trunc
        self.polarization = polarization
        self.plot = plot

        # Will be filled in during basis construction
        self.RB: Optional[List[List[Tuple[int, int]]]] = None
        self.UB: Optional[List[List[Tuple[int, int]]]] = None
        self.UB_plot: Optional[List[Tuple[int, int]]] = None
        self.EB: Optional[List[List[Tuple[int, int, int]]]] = None
        self.CB: Optional[List[Tuple[int, int, int]]] = None
        self.P_list: Optional[List[int]] = None
        self.Q_list: Optional[List[int]] = None
        self.Q_lists: Optional[List[List[int]]] = None
        self.dim: Optional[int] = None
        self.WE_p: Optional[dict] = None
        self.WE_m: Optional[dict] = None

    @staticmethod
    def _make_subbasis_unique(SB: List[Tuple[int, int]]) -> List[Tuple[int, int]]:

        unique_subbasis = []
        for rough_tuple in SB:
            if rough_tuple not in unique_subbasis:
                unique_subbasis.append(rough_tuple)
        return unique_subbasis

    def _make_rough_basis_unique(self) -> None:
        UB = [self.RB[0]]

        for i, Qi_basis in enumerate(self.RB[1:]):
            unique_Qi_basis = []
            unique_Qj_basis = []
            for Qj_basis in self.RB[: i + 1]:
                unique_Qj_basis += Qj_basis
            for rough_tuple in Qi_basis:
                if rough_tuple not in unique_Qj_basis:
                    unique_Qi_basis.append(rough_tuple)
            UB.append(unique_Qi_basis)

        self.UB = UB

    def _get_rough_basis(self) -> None:
        next_possibles = [(x[1], x[2]) for x in self.essential_states]

        RB = []
        paths_traversed = 0

        while paths_traversed < self.N_trunc:
            Qi_basis = []
            looparray = np.copy(next_possibles)
            for l, k in looparray:
                if self.polarization == "linear":
                    if l - 1 >= 0:
                        Qi_basis += [
                            (l + 1, k + 1),
                            (l + 1, k - 1),
                            (l - 1, k + 1),
                            (l - 1, k - 1),
                        ]
                    else:
                        Qi_basis += [(l + 1, k + 1), (l + 1, k - 1)]
                else:
                    Qi_basis += [(l + 1, k + 1), (l + 1, k - 1)]
                    if abs(k - 1) <= (l - 1):
                        Qi_basis += [(l - 1, k - 1)]
                    if abs(k + 1) <= (l - 1):
                        Qi_basis += [(l - 1, k + 1)]

            Qi_basis = self._make_subbasis_unique(Qi_basis)
            RB.append(Qi_basis)
            paths_traversed += 1
            next_possibles = Qi_basis

        self.RB = RB

    def _get_expanded_basis(self, Edict: dict) -> None:
        EB = [self.essential_states]
        eps = 1e-10
        for Qi_basis in self.UB:
            expanded_Qi = []
            for l, k in Qi_basis:

                n_max_l = len(Edict[l]) - 2
                n_ar = list(range(l + 1, n_max_l + 1))

                for n in n_ar:
                    # the GS has approximately energy 0, but with floating point errors, therefore we need > -eps
                    if ((n, l, k) not in self.essential_states) and Edict[l][n] > -eps: 
                        expanded_Qi.append((n, l, k))

            EB.append(expanded_Qi)

        self.EB = EB

    def _get_P_and_Q_list(self) -> None:
        P_list = []
        for i, nlk in enumerate(self.CB):
            if nlk in self.essential_states:
                P_list.append(i)

        Q_list = []
        for i in range(len(self.CB)):
            if i not in P_list:
                Q_list.append(i)

        self.P_list = P_list
        self.Q_list = Q_list

    def _get_complete_basis(self) -> None:
        CB = []
        for Qi in self.EB:
            for tuple in Qi:
                CB.append(tuple)

        self.CB = CB

    def _get_Q_lists(self) -> None:
        Q_lists = []

        for i, Qi in enumerate(self.EB[1:]):
            Qim1 = sum([len(self.EB[j]) for j in range(i + 1)])
            Qilists = list(range(Qim1, Qim1 + len(Qi)))
            Q_lists.append(Qilists)

        self.Q_lists = Q_lists

    def get_basis(self, Edict: dict) -> None:
        self._get_rough_basis()
        self._make_rough_basis_unique()
        self._get_expanded_basis(Edict)
        self._get_complete_basis()
        self._get_P_and_Q_list()

        num_coeff = len(self.P_list) + len(self.Q_list)
        self.dim = num_coeff

        self._get_Q_lists()

        if self.polarization == "circular":
            WE_p, WE_m = create_WE_dict(self.UB, self.essential_states)
            self.WE_p = WE_p
            self.WE_m = WE_m

        if self.plot:
            UB_plot = []
            for i in range(len(self.UB)):
                UB_plot += self.UB[i]
            self.UB_plot = UB_plot
            self.plot_basis()

    @staticmethod
    def get_fancy_l(l):
        if l == 0:
            fancy_l = "s"
        elif l == 1:
            fancy_l = "p"
        elif l == 2:
            fancy_l = "d"
        elif l == 3:
            fancy_l = "f"
        elif l == 4:
            fancy_l = "g"
        elif l == 5:
            fancy_l = "h"
        else:
            fancy_l = l
        return fancy_l

    def convert_tuple_for_graphics(self):
        fancy_basis = []
        for (l, k_or_m) in self.UB_plot:
            fancy_l = self.get_fancy_l(l)
            fancy_basis.append((fancy_l, k_or_m))

        return fancy_basis

    def convert_basis_for_graphics(self):
        fancy_basis = []
        for (n, l, k_or_m) in self.essential_states:
            fancy_l = self.get_fancy_l(l)
            fancy_basis.append((n, fancy_l, k_or_m))

        return fancy_basis

    def plot_basis(self) -> None:
        fig, ax = plt.subplots(1, dpi=300)

        fancy_basis = self.convert_tuple_for_graphics()
        fancy_essential = self.convert_basis_for_graphics()

        if self.polarization == "linear":
            k_or_m_str = "k"
            sign = 1
        else:
            k_or_m_str = "m"
            sign = -1

        poss_l = [x[0] for x in self.UB_plot]
        poss_k_or_m = [sign * x[1] for x in self.UB_plot]

        ax.set_title("$(l,%s)$ basis of the Floquet Hamiltonian" % k_or_m_str)

        colors = [
            "bisque",
            "lightcyan",
            "lavenderblush",
            "lightyellow",
            "mintcream",
            "lavender",
            "antiquewhite",
            "linen",
            "gainsboro",
            "aliceblue",
            "cornsilk",
        ]

        for (l, k_or_m), (fancy_l, k_or_m) in zip(self.UB_plot, fancy_basis):
            ax.scatter(sign * k_or_m, l, color="none")
            ax.text(
                sign * k_or_m,
                l,
                r"$|%s, %d \rangle $" % (fancy_l, k_or_m),
                color="black",
                verticalalignment="center",
                horizontalalignment="center",
                bbox=dict(
                    facecolor=colors[l], edgecolor="none", boxstyle="round,pad=0.2"
                ),
            )

        if self.N_trunc < 2:
            for (n, l, k_or_m), (n, fancy_l, k_or_m) in zip(
                self.essential_states, fancy_essential
            ):
                ax.scatter(sign * k_or_m, l, color="none")
                ax.text(
                    sign * k_or_m,
                    l,
                    r"$|%d %s, %d \rangle $" % (n, fancy_l, k_or_m),
                    color="black",
                    verticalalignment="center",
                    horizontalalignment="center",
                    bbox=dict(
                        facecolor=colors[l], edgecolor="black", boxstyle="round,pad=0.2"
                    ),
                )
        else:
            for (n, l, k_or_m), (n, fancy_l, k_or_m) in zip(
                self.essential_states, fancy_essential
            ):
                ax.scatter(sign * k_or_m, l, color="none")
                ax.text(
                    sign * k_or_m,
                    l,
                    r"$|%s, %d \rangle $" % (fancy_l, k_or_m),
                    color="black",
                    verticalalignment="center",
                    horizontalalignment="center",
                    bbox=dict(
                        facecolor=colors[l], edgecolor="black", boxstyle="round,pad=0.2"
                    ),
                )

        ax.set_xticks(np.array(list(range(min(poss_k_or_m), max(poss_k_or_m) + 1))))
        ax.set_xticklabels(
            sign * np.array(list(range(min(poss_k_or_m), max(poss_k_or_m) + 1)))
        )
        ax.set_yticks(list(range(20)))
        ax.set_yticklabels(list(range(20)))

        ax.set_xlim(max(poss_k_or_m) + 0.9, min(poss_k_or_m) - 0.9)
        ax.set_ylim(-0.9, max(poss_l) + 0.9)

        ax.set_xlabel(
            r"Possible $%s$ values ($\longrightarrow\  \it{photons\ absorbed}$)"
            % k_or_m_str
        )
        ax.set_ylabel("Possible $l$ values")

        fig.tight_layout()
        plt.show()
        plt.close()
