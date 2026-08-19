# Instructions

- The file `minimalmodel.ipynb` contains the calculations for Fig. 1.
- The file `RubidiumLinearPolarization.ipynb` contains the calculations for Fig. 2.
- The file `Helium1s3p.ipynb` contains the calculations for Fig. 3.

## Installation

- There are no exotic functions used, just basic `numpy`, `scipy`, `sympy`, and `matplotlib` functionalities. Python versions >= 3.8.? should work. Furthermore, you need `notebook` (or `jupyter-lab`), `ipywidgets` (should be packaged with `jupyter-lab`) and `tqdm` _(the latter two are used for fancy loading bars)_. If you use `conda`, you can simply create a new `conda` environment based on the `yaml` file that is included:
  ```bash
  (base) yourmachine$ conda env create -f condaenv.yml
  (base) yourmachine$ conda activate FloquetJazz
  ```
  Now, you can simply start the Jupyter Notebook and get going.
  
# Atomic parameters

- The atomic parameters are taken from a non-public code solving the time-independent problem for rubidium with the SAE potential mentioned in the text, and the time-independent problem for helium using configuration-interaction singles.

# DOI

https://doi.org/10.5281/zenodo.22009587
