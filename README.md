# Model Order Reduction for the parametrized Navier–Stokes equations

**FOM · POD-Galerkin · POD-NN · PINN**

Project for the *Model Order Reduction* course, Politecnico di Torino (A.Y. 2025–2026).
Authors: Alessio Massenzana, Piergiorgio Graziano.

The project compares three reduced-order strategies against a Finite Element full-order model (FOM) for a steady,
parametrized, incompressible Navier–Stokes problem, in terms of **accuracy** and **online speed-up**.

---

## The problem

Given $\mu = (\mu_0, \mu_1) \in \mathcal{P} = [0.1, 10] \times [1, 3]$, find $(\mathbf{u}, p)$ on $\Omega = (0,1)^2$ such that

$$
\begin{cases}
-\mu_0 \Delta \mathbf{u} + (\mathbf{u}\cdot\nabla)\mathbf{u} + \nabla p = \mathbf{f}(\mathbf{x};\mu_1) & \text{in } \Omega \\
\nabla \cdot \mathbf{u} = 0 & \text{in } \Omega \\
\mathbf{u} = \mathbf{0} & \text{on } \partial\Omega \\
p(0,0) = 0
\end{cases}
$$

- $\mu_0$ (viscosity) enters the problem **affinely**.
- The forcing term $\mathbf{f}(\mathbf{x};\mu_1)$ is **non-affine** in $\mu_1$, so it has to be reassembled online.
- The convective term makes the problem **non-linear**, so it is solved with Newton's method.

## Methods

| Method | Description |
|---|---|
| **FOM** | Taylor–Hood $\mathbb{P}_2$–$\mathbb{P}_1$ finite elements (built with [PyPolyDiM](https://pypi.org/project/pypolydim/)), Newton's method with tolerance $10^{-8}$. Validated against a manufactured solution. |
| **POD-Galerkin** | POD of the velocity, pressure and **supremizer** snapshots (supremizer enrichment recovers inf-sup stability in the reduced space), $H^1$ inner product for the velocity, energy-based truncation with tolerance `tol`, reduced Newton iterations online. |
| **POD-NN** | Same POD basis. A fully connected network (4 × 200, tanh) learns the map $(\mu_0,\mu_1) \mapsto \boldsymbol{\alpha}$ from the reduced coefficients of the **same snapshots** used to build the basis. Online cost = one forward pass + $V_N \boldsymbol{\alpha}$. |
| **PINN** | Meshless network $(x, y, \mu_0, \mu_1) \mapsto (u_x, u_y, p)$ trained on the PDE residuals (momentum + incompressibility) plus a pressure-gauge loss. Homogeneous Dirichlet conditions are imposed exactly through the factor $x(1-x)\,y(1-y)$. Evaluated at the FEM DOFs for comparison. |

## Repository structure

```
.
├── ProjectFinal.ipynb          # main notebook: all experiments and the results analysis
├── Validation_FOM.ipynb        # FOM validation with a manufactured solution
├── other_utilities.py          # helper functions (sparse matrices, plots), imported from the parent folder
├── Analisi Risultati/          # CSV results and plots (generated)
├── saved_models/               # POD bases, POD-NN and PINN checkpoints, FOM test solutions (generated)
├── Export/                     # meshes and VTK solutions (generated)
└── Model_Order_Reduction___Project_1.pdf   # report
```

### `ProjectFinal.ipynb`

1. **Configuration**: all experiment parameters are set in a single cell (`mesh_sizes`, `num_snaps`, `tols`, network and PINN hyperparameters, test-set size).
2. **FOM**: operator assembly, Newton solver, plotting, error norms.
3. **POD**: supremizers, snapshots, covariance matrices, reduced basis, online Galerkin evaluation.
4. **POD-NN**: network, training, online evaluation.
5. **Experiment: FOM / POD / POD-NN on different meshes**
   - for each mesh, the FOM snapshots are computed **once** with `max(num_snaps)` parameters; smaller training sets are nested subsets of it
   - covariance matrices are built once; for each `num_snap`, only the corresponding block is used
   - the FOM solutions on the test set (100 random parameters) are computed once per mesh and reused by every model
   - results are appended to `results_ROM.csv` after each configuration
6. **PINN**: training (or loading a saved model) and evaluation on every mesh, reusing the stored FOM test solutions. Results go to `results_PINN.csv`.
7. **Results analysis**: errors vs. $h$, `tol` and number of snapshots; speed-up vs. $h$; speed-up comparison of the three methods; error vs. speed-up scatter plot; summary tables.

## Requirements

```
numpy  scipy  matplotlib  pandas  tqdm  vtk  torch  pypolydim
```

```bash
pip install numpy scipy matplotlib pandas tqdm vtk torch pypolydim==3.0.4
```

> **Note.** The code uses the PyPolyDiM 3.0.x API. Version 4.x changed some signatures
> (e.g. `create_mesh_2_d`, `compute_mesh_2_d_geometry_data`), and 3.0.5 returned incomplete sparse operators in our tests.

`other_utilities.py` must be in the folder **above** the notebook (`sys.path.insert(1, '../')`), or the path must be changed accordingly.

A CUDA GPU is optional. It is used automatically for POD-NN and PINN training and inference when available.

## Usage

1. Set the parameters in the configuration cell, for example:
   ```python
   mesh_sizes = [1e-2, 5e-3, 1e-3, 5e-4]
   num_snaps  = [100, 250, 500, 1000]
   tols       = [1e-2, 1e-3, 1e-4, 1e-5]
   TRAIN_PINN = True      # False -> load saved_models/pinn_ns_model.pt
   ```
2. Run the notebook from top to bottom. The POD / POD-NN experiment can also be run alone, stopping before the PINN section.
3. The outputs are written to `Analisi Risultati/` (CSV files and `plots/`), `saved_models/` and `Export/`.

The full grid (4 meshes × 4 snapshot sizes × 4 tolerances = 64 POD-NN trainings) is expensive: training the networks takes most of the run time, so a GPU is recommended.

## Main findings

- **POD-Galerkin** is the most accurate reduced model: the error decreases steadily as `tol` decreases (below 0.5% in $H^1$ for `tol = 1e-5`). Its speed-up is modest (about 1.3–2.7), because every online solve still needs reduced Newton iterations with full-order assembly of the non-affine and non-linear terms.
- **POD-NN** reaches speed-ups of order $10^3$ on the finest mesh, with errors of a few percent. Its accuracy depends much more than POD's on the number of training snapshots, and stops improving at the smallest tolerances.
- **PINN** is meshless and the cheapest method to evaluate pointwise, especially on GPU, but it is the least accurate with respect to the FOM, particularly in the $H^1$ norm.

All reduced models gain more over the FOM as the mesh is refined: the FOM cost grows with the number of DOFs, while the size of the reduced basis stays roughly constant.

See the report for the full discussion.
