# XANE(3)

E3GNN-XANES is an E(3)-equivariant graph neural network for predicting X-ray Absorption Near Edge Structure (XANES) spectra from periodic atomistic structures. It builds PBC-aware PyTorch Geometric graphs from ASE structures, pools over tagged absorber atoms, and reconstructs spectra from learned coefficients over a multi-scale Gaussian basis.

## What Is Implemented

- PBC-aware graph construction from ASE `Atoms` objects using ASE neighbor lists.
- Absorber masks from ASE atom tags, including support for single-site and multi-site absorber masks.
- E(3)-equivariant message passing with `e3nn` irreps and tensor-product interaction blocks.
- Absorber-query attention pooling for absorber-conditioned spectral context.
- Multi-scale Gaussian spectral basis plus an optional learned sigmoid edge background.
- Composite training loss with intensity MSE, first-derivative matching, second-derivative matching, and optional E0 prediction.
- FDMNES output ingestion into an ASE SQLite database.
- Materials Project XAS ingestion into the same ASE SQLite database format.
- Single-structure and batch database inference from self-contained training checkpoints.
- Single-GPU and multi-GPU training through Hugging Face Accelerate.

## Repository Layout

```text
E3GNN_xanes/
|-- configs/
|   `-- config.yaml                 # Model, training, data, inference, and wandb settings
|-- src/
|   |-- data/
|   |   |-- assemble_dataset.py     # FDMNES directory tree -> ASE SQLite DB
|   |   |-- assemble_mp_dataset.py  # Materials Project XAS -> ASE SQLite DB
|   |   |-- dataset.py              # ASE DB / ASE Atoms -> PyG graphs
|   |   |-- preprocess.py           # Manual PyG cache generation
|   |   `-- utils.py                # Spectrum normalization and E0 diagnostics
|   |-- model/
|   |   |-- basis.py                # Multi-scale Gaussian basis and edge background
|   |   |-- gnn.py                  # Main E3GNN architecture
|   |   |-- layers.py               # Equivariant interaction blocks
|   |   `-- pooling.py              # Absorber-query attention
|   |-- eval_validation.py          # Validation plotting helper
|   |-- inference.py                # Checkpoint loading and prediction CLI
|   |-- loss.py                     # Spectrum loss
|   |-- train.py                    # Training entry point, Accelerate-aware
|   `-- visualization.py            # Plotting utilities
|-- tests/
|-- requirements.txt
|-- pyproject.toml
`-- README.md
```

## Environment

The pinned requirements currently target Python 3.12, PyTorch 2.8.0, CUDA 12.8, and matching PyG wheels.

```bash
conda create -n gnn_xanes python=3.12
conda activate gnn_xanes
pip install -r requirements.txt
pip install -e .
```

If you need a CPU-only or different CUDA build, install the matching PyTorch and PyG wheels first, then install the remaining packages from `requirements.txt` with the index lines adjusted.

## Data Contract

Training data is an ASE SQLite database. Each database row should contain:

- An ASE `Atoms` object with cell and PBC information.
- Absorber atoms marked with `tag == 1`.
- An unnormalized XANES array stored in `row.data["xanes"]` with shape `(N, 2)`, where column 0 is energy and column 1 is intensity.
- Searchable metadata such as `source`, `absorber_z`, `n_atoms`, and `E0`.

`XANESDataset` normalizes the spectrum during graph processing, interpolates it onto the configured relative-energy grid, and converts each database row into one PyG `Data` graph with `z`, `pos`, `cell`, `edge_index`, `edge_shift`, `absorber_mask`, `y`, and `E0`.

Multi-absorber rows are supported: if more than one atom is tagged, the model sees a multi-atom `absorber_mask` and learns the row-level target spectrum. This is the expected representation for averaged spectra.

The PBC shift is stored as a Cartesian displacement so the model uses

```text
edge_vector = pos[dst] - pos[src] + edge_shift
```

## Build A Dataset From FDMNES Outputs

The FDMNES assembly script recursively scans calculation folders. Each valid calculation directory is expected to contain:

- `fdmnes_in.txt`
- a `*conv.txt` spectrum file
- a `*stdout.txt` file containing a single `E_edge = ... eV` value

Run:

```bash
python src/data/assemble_dataset.py --data_path /path/to/fdmnes/runs --output_path /path/to/output_dir
```

The current script writes `xanes_data_test.db` inside `--output_path`.

## Build A Dataset From Materials Project XAS

The MP assembly script queries the Materials Project XAS endpoint and writes the same ASE DB structure used by the FDMNES path. It stores the unnormalized spectrum in `row.data["xanes"]`, tags absorber atoms, and stores tabulated absolute edge energy in `E0`.

```bash
python src/data/assemble_mp_dataset.py --api_key YOUR_MP_API_KEY --output_path /path/to/output_dir --db_name mp_xanes_data.db --edge K --spectrum_type XANES
```

Useful options:

- `--elements Fe Cr Ni` restricts the absorbing elements queried.
- `--max_docs 100` limits the number of MP XAS documents for a smoke test.
- `--chunk_size 1000` controls MP API pagination size.
- If `absorbing_index` is absent in the MP record, all atoms with the absorbing element are tagged. This keeps averaged MP spectra as multi-absorber training examples.

The MP script uses `xraydb` tabulated edge energies for `E0`. The saved spectrum axis is edge-referenced, while `E0` preserves the absolute edge energy for plotting or reconstruction.

## Preprocess Graphs

Training can build the PyG cache automatically, but explicit preprocessing is useful before large runs:

```bash
python src/data/preprocess.py --db_path /path/to/xanes_data_test.db --root processed --rmax 5.0 --emin -30.0 --emax 100.0 --num_energy_points 150 --preprocess
```

The cache file is written under `<root>/processed/` and can later be loaded directly with `data.processed_path`.

## Train

Edit `configs/config.yaml` so the data block points to either a database or a processed PyG cache:

```yaml
data:
  root: "processed"
  db_path: "/path/to/xanes_data_test.db"
  processed_path: null
  r_max: 5.0
  preprocess: false
```

The default model does not train an E0 prediction head:

```yaml
model:
  pred_E0: false
```

Single-process training:

```bash
python src/train.py --config configs/config.yaml
```

Multi-GPU training uses Accelerate:

```bash
accelerate launch src/train.py --config configs/config.yaml
```

Notes:

- `src/train.py` currently accepts a config file path through `--config`; ordinary Hydra CLI overrides are not wired through this wrapper.
- `model.emin`, `model.emax`, and `model.num_energy_points` define the relative-energy grid used for training.
- `training.save_path` defaults to `best_model.pt`.
- `training.log_path` defaults to `training.log`.
- `training.num_val_samples` controls the validation plot generated after training.
- W&B is disabled by default with `wandb.mode: "disabled"`.
- `Accelerator` handles device placement, distributed data loading, gradient synchronization, metric reduction, and main-process checkpoint/plot writing.

## Inference And Plot Axes

Inference behavior is controlled by the `inference` block saved in the checkpoint:

```yaml
inference:
  energy_axis: "absolute" # "relative" or "absolute"
  e0_source: "tabulated"  # "tabulated" or "predicted"
```

The default is to train and evaluate spectra on the relative-energy grid, then plot or save inference outputs on an absolute-energy axis by adding tabulated `E0`. If `energy_axis: "relative"`, outputs stay on the model grid. If `e0_source: "predicted"` is requested but `model.pred_E0` is false, the code leaves the axis relative because no predicted E0 exists.

Single structure prediction:

```bash
python src/inference.py --checkpoint best_model.pt --structure structure.cif --absorber_z 26 --output prediction.png
```

Use `--absorber_z` to tag all atoms with a given atomic number, or `--tag_absorbers` to tag explicit zero-based atom indices:

```bash
python src/inference.py --checkpoint best_model.pt --structure POSCAR --tag_absorbers 0 3
```

Batch database prediction:

```bash
python src/inference.py --checkpoint best_model.pt --db /path/to/xanes_data_test.db --absorber_z 26 --plot_db --output predictions.npz
```

With `--plot_db`, per-row plots are written to `db_predictions/`.

## Validation Plots

After training, `training.num_val_samples` controls the automatic validation plot generated from the best checkpoint. You can also regenerate validation plots from a checkpoint:

```bash
python src/eval_validation.py --checkpoint best_model.pt --db /path/to/xanes_data_test.db --output val_evaluation.png --num_samples 6
```

Losses and MSE values are computed on the relative, normalized target spectra. The plotted x-axis follows the checkpoint `inference` block.

## Tests And Checks

The data pipeline smoke test builds a small temporary ASE DB and verifies the generated PBC-aware graphs:

```bash
python tests/test_data.py
```

The broader pytest suite currently includes older synthetic-fixture checks that may need cleanup before they pass end to end. Once those fixtures are refreshed, run:

```bash
python -m pytest tests
```

Some helper scripts in `tests/` are exploratory checks rather than polished pytest tests, so failures there should be interpreted against the current code path before treating them as model regressions.

## Model Summary

The model predicts spectral basis coefficients from absorber-centered invariant features:

```text
spectrum(E) = sum_k coeff_k * basis_k(E)
```

The basis is a set of fixed-width Gaussian groups with learnable centers, optionally augmented with a learnable sigmoid-like background term. The training objective is

```text
L = MSE(y_pred, y_true)
  + lambda_grad * MSE(dy_pred/dE, dy_true/dE)
  + lambda_lap  * MSE(d2y_pred/dE2, d2y_true/dE2)
  + lambda_e0   * L1(E0_pred, E0_true)
```

`pred_E0` is disabled by default. For the current MP/FDMNES workflow, `E0` is primarily metadata used to recover absolute plot axes from relative spectra.
