from typing import Union, Tuple, List, Optional
import numpy as np
import scipy as sc
from tqdm import tqdm
from .effective_hamiltonian import EffectiveHamiltonianBuilder
from ..floquethamiltonian import EigenBasisFloquetBuilder, SmallFloquetBuilder
from .interpolation import EffectiveHamiltonianInterpolator

class Interpolator1D(EffectiveHamiltonianInterpolator):
    def __init__(
        self,
        builder: Union[EigenBasisFloquetBuilder, SmallFloquetBuilder],
        which_axis: str,
        which_H_eff: str
    ):
        
        self.builder = builder

        assert which_axis in {"frequency", "intensity"}, "Must be either 'frequency' or 'intensity'!"
        self.which_axis = which_axis
        
        self._check_H_eff_method_validity(which_H_eff)
        self.which_H_eff = which_H_eff

        # might be assigned later
        self.index_list: Optional[List[int]] = None
        self.H_eff_array: Optional[np.ndarray] = None
        self.H_eff_H_array: Optional[np.ndarray] = None
        self.basischange_array: Optional[np.ndarray] = None
        self.Lambda_array: Optional[np.ndarray] = None

        self.interpolators = {} # will be filled in
        self.valid_interpolators = {"H_eff", "H_eff_H", "basischange", "Lambda"}


    def _check_H_eff_method_validity(self, which_H_eff):
        self.builder.prepare_for_effective_Hamiltonian(1, 1) # dummy values
        HeffBuild = EffectiveHamiltonianBuilder(self.builder)

        if which_H_eff not in HeffBuild.valid_H_eff:
            raise ValueError(
                f"Unknown effective Hamiltonian method: compute_{which_H_eff}. Valid options are {sorted(HeffBuild.valid_H_eff)}"
            )

    def do_parameter_scan(self, 
                          coarse_1D: np.ndarray, 
                          freq_or_E_0: float, 
                          orthogonalize: bool = False, 
                          compute_Lambdas: bool = False, 
                          state_tuples: List[Tuple[int,int,int]] = None, **kwargs):

        if self.which_axis == 'frequency':
            E_0 = freq_or_E_0
        else:
            omega = freq_or_E_0

        if compute_Lambdas:
            if state_tuples is None:
                raise ValueError("Don't know which Lambdas to compute. Provide 'state_tuples' in format List[Tuple[int,int,int]]!")
            else:
                index_list = [self.builder.Q_index_from_tuple(state_tuple) for state_tuple in state_tuples]
                self.index_list = index_list

        N = len(coarse_1D)
        ess_len = len(self.builder.essential_states)
        H_eff_array = np.zeros((N, ess_len, ess_len), dtype=np.complex128)
        if orthogonalize:
            H_eff_H_array = np.zeros((N, ess_len, ess_len), dtype=np.complex128)
            basischange_array = np.zeros((N, ess_len, ess_len), dtype=np.complex128)
        if compute_Lambdas:
            Lambda_array = np.zeros((N, len(self.index_list), ess_len), dtype=np.complex128)
            chi_slice = np.ix_(self.index_list, self.builder.P_list)

        for i, freq_or_E_0 in tqdm(
            enumerate(coarse_1D), desc="Total progress", total=N
        ):
            
            if self.which_axis == 'frequency':
                omega = freq_or_E_0
            else:
                E_0 = freq_or_E_0

            self.builder.prepare_for_effective_Hamiltonian(omega, E_0)
            HeffBuild = EffectiveHamiltonianBuilder(self.builder)
            method = getattr(HeffBuild, f"compute_{self.which_H_eff}")

            if orthogonalize or compute_Lambdas:
                H_eff, chi = method(return_chi = True, **kwargs)
                H_eff_array[i, :, :] = H_eff
                if orthogonalize:
                    chichi = chi.T @ chi
                    P_chichi = HeffBuild.P + chichi
                    P_chichi_half = sc.linalg.fractional_matrix_power(P_chichi, 0.5)
                    P_chichi_half_inv = sc.linalg.inv(P_chichi_half)

                    H_eff_basischange = P_chichi_half @ H_eff @ P_chichi_half_inv
                    H_eff_H = 0.5*(H_eff_basischange.T + H_eff_basischange)
                    H_eff_H_array[i, :, :] = H_eff_H
                    basischange_array[i, :, :] = P_chichi_half_inv
                if compute_Lambdas:
                    Lambda_array[i, :, :] = chi[chi_slice]
            else:
                H_eff = method(**kwargs)
                H_eff_array[i, :, :] = H_eff
                    
        self.H_eff_array = H_eff_array
        if orthogonalize:
            self.H_eff_H_array = H_eff_H_array
            self.basischange_array = basischange_array
        if compute_Lambdas:
            self.Lambda_array = Lambda_array

    def interpolate(self, coarse_1D: np.ndarray, orthogonalize: bool = False, compute_Lambdas: bool = False):
        H_eff_interpol = sc.interpolate.CubicSpline(coarse_1D, self.H_eff_array, axis=0)
        self.interpolators["H_eff"] = H_eff_interpol
        
        if orthogonalize:
            H_eff_H_interpol = sc.interpolate.CubicSpline(coarse_1D, self.H_eff_H_array, axis=0)
            basischange_interpol = sc.interpolate.CubicSpline(coarse_1D, self.basischange_array, axis=0)
            self.interpolators["H_eff_H"] = H_eff_H_interpol
            self.interpolators["basischange"] = basischange_interpol
        if compute_Lambdas:
            Lambda_interpol = sc.interpolate.CubicSpline(coarse_1D, self.Lambda_array, axis=0)
            self.interpolators["Lambda"] = Lambda_interpol

    def scan_and_interpolate(self, 
                             coarse_1D: np.ndarray, 
                             freq_or_E_0: float, 
                             orthogonalize: bool = False, 
                             compute_Lambdas: bool = False, 
                             state_tuples: List[Tuple[int,int,int]] = None, **kwargs
    ):
        """Wrapper for scan + interpolation
        """
        self.do_parameter_scan(coarse_1D, 
                               freq_or_E_0, 
                               orthogonalize = orthogonalize, 
                               compute_Lambdas = compute_Lambdas, 
                               state_tuples = state_tuples, **kwargs)
        self.interpolate(coarse_1D, orthogonalize=orthogonalize, compute_Lambdas=compute_Lambdas)

    def evaluate_singlepoint(self, parameter, which_to_interpolate: str = 'H_eff'):
        if which_to_interpolate not in self.valid_interpolators:
            raise ValueError(f"I do not know {which_to_interpolate}. Valid options are {list(self.valid_interpolators)}.")
        return self.interpolators[which_to_interpolate](parameter)
    
    def evaluate_bulk(self, dense_1D, which_to_interpolate: str = 'H_eff'):
        if which_to_interpolate not in self.valid_interpolators:
            raise ValueError(f"I do not know {which_to_interpolate}. Valid options are {list(self.valid_interpolators)}.")
        return self.interpolators[which_to_interpolate](dense_1D)