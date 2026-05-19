# E3GNN-XANES

E3GNN-XANES is an E(3)-equivariant graph neural network for predicting X-ray Absorption Near Edge Structure (XANES) spectra from periodic atomistic structures. It builds PBC-aware PyTorch Geometric graphs from ASE structures, pools over tagged absorber atoms, conditions on absorber element and spectroscopic core level, and predicts spectra directly over processed energy bins by default. A Gaussian-basis spectrum readout is still available for experiments that need a continuous readout basis.

## What Is Implemented

- PBC-aware graph construction from ASE `Atoms` objects using ASE neighbor lists.
- Absorber masks from ASE atom tags, including support for single-site and multi-site absorber masks.
- E(3)-equivariant message passing with `e3nn` irreps and tensor-product interaction blocks.
- Absorber-query attention pooling for absorber-conditioned spectral context.
- Direct spectrum readout by default, with an optional multi-scale Gaussian basis readout and configurable learned sigmoid edge background.
- Absorber-Z-routed readout experts through `ReadoutMoEHead`.
- First-class `core_level` conditioning for mixed K/L datasets.
- Composite training loss with intensity MSE, first-derivative matching, second-derivative matching, and absolute-origin prediction enabled by default.
- PyG on-disk graph caches for large datasets and distributed training.
- Fixed index-split generation for small/medium tuning subsets plus tune/final validation sets.
- FDMNES output ingestion into an ASE SQLite database.
- Materials Project XAS ingestion into the same ASE SQLite database format.
- Single-structure and batch database inference from self-contained training checkpoints.
- Single-GPU and multi-GPU training through Hugging Face Accelerate, with BF16/TF32 support on A100-class GPUs.

## Repository Layout

```text
E3GNN_xanes/
|-- configs/
|   `-- config.yaml                 # Model, training, data, inference, and wandb settings
|-- src/
|   |-- data/
|   |   |-- assemble_dataset.py     # FDMNES directory tree -> ASE SQLite DB
|   |   |-- assemble_mp_dataset.py  # Materials Project XAS -> ASE SQLite DB
|   |   |-- core_levels.py          # Canonical K/L core-level labels and ids
|   |   |-- dataset.py              # ASE DB / ASE Atoms -> PyG graphs
|   |   |-- make_splits.py          # Fixed train/tune/final split index files
|   |   |-- preprocess.py           # Manual PyG cache generation
|   |   |-- scan_core_levels.py     # Inspect core-level labels in raw ASE DBs
|   |   `-- utils.py                # Spectrum normalization and E0 diagnostics
|   |-- model/
|   |   |-- basis.py                # Multi-scale Gaussian basis and edge background
|   |   |-- gnn.py                  # Main E3GNN architecture
|   |   |-- layers.py               # Equivariant interaction blocks
|   |   |-- pooling.py              # Absorber-query attention
|   |   `-- readout.py              # Absorber-Z-routed readout heads
|   |-- eval_validation.py          # Validation plotting helper
|   |-- inference.py                # Checkpoint loading and prediction CLI
|   |-- loss.py                     # Spectrum loss
|   |-- config.py                   # Typed config helpers for programmatic use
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
conda create -n gnn_env python=3.12
conda activate gnn_env
pip install -r requirements.txt
pip install -e .
```

If you need a CPU-only or different CUDA build, install the matching PyTorch and PyG wheels first, then install the remaining packages from `requirements.txt` with the index lines adjusted.

The cuEquivariance tensor-product backend is optional and intended for Linux CUDA training environments. To try it after the base environment is installed:

```bash
pip install -r requirements-cueq.txt
```

Both the PyTorch frontend and the `cuequivariance-ops-torch-cu12` CUDA kernel package are required; the model refuses `equivariance_backend: "cueq"` if the kernel package is missing.

## Data Contract

Training data is an ASE SQLite database. Each database row should contain:

- An ASE `Atoms` object with cell and PBC information.
- Absorber atoms marked with `tag == 1`.
- An unnormalized XANES array stored in `row.data["xanes"]` with shape `(N, 2)`, where column 0 is energy and column 1 is intensity.
- Searchable metadata such as `source`, `absorber_z`, spectroscopic `edge` / `core_level`, `n_atoms`, always-present `energy_origin_abs`, and optional physical `E0`.

Older ASE DBs, processed graph caches, and checkpoints from before the current
`energy_origin_abs` / `core_level` / `energy_support_count_by_z_core` schema are
not supported. Regenerate the DB, processed cache, and model checkpoint when
the schema changes.

`XANESDataset` and `XANESOnDiskDataset` normalize the spectrum during graph processing and convert each database row into one PyG `Data` graph with `z`, `pos`, `cell`, `edge_index`, `edge_shift`, `absorber_mask`, `absorber_z`, `core_level`, `y`, `energy_origin_abs`, and `E0`. `model.pred_E0_target` defines the spectrum coordinate system: `"E0"` uses `absolute_energy - E0`, while `"energy_origin"` uses `absolute_energy - energy_origin_abs`. With `energy_grid_mode: "fixed"`, spectra are interpolated onto the configured active grid and rows that do not cover that grid are skipped. With `energy_grid_mode: "native"`, each row keeps its own min/max energy bounds as `data.energy`; rows that do not already have `num_energy_points` samples are resampled within their own bounds, so rows do not need to share the same min/max energy.

`energy_origin_abs` is stored in raw absolute eV for every processed graph and is the first/minimum absolute energy point used as the local zero. `E0` is the physical/reference edge energy and is finite only when the source provides it. When `model.pred_E0: true`, `model.pred_E0_target` chooses the learned scalar: `"E0"` requires finite `data.E0` for every graph, while `"energy_origin"` uses `data.energy_origin_abs` and works for absolute-only L-edge rows. The checkpoint stores the selected target kind plus the `(Z, core_level)` mean/std table needed to convert predictions back to eV. It also stores a training-split energy-support count table with shape `(Z, core_level, energy_bin)`, used by native-grid inference to mask bins that were never supervised for that absorber/core pair.

By default preprocessing also skips rows whose active spectrum grid does not include `0 eV`.

Spectrum normalization is configurable:

- `edge_step` uses pre-edge subtraction and post-edge scaling. This is best for wide FDMNES spectra with enough range before and after the edge.
- `per_element` divides each raw spectrum by one fixed robust scale for its absorber-element/core-level pair. This keeps absorption non-negative and preserves comparisons between spectra of the same `(Z, core_level)` pair while giving the optimizer a stable target range.
- `per_spectrum` divides each raw spectrum by its own robust percentile scale. It preserves spectral shape while removing absolute-amplitude variation, and skips spike-like rows whose normalized maximum exceeds `spectrum_max_after_normalization`.
- `none` uses stored intensities directly.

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
python src/data/assemble_dataset.py --data_path /path/to/fdmnes/runs --output_path /path/to/output_dir --edge K
```

The current script writes `xanes_data_test.db` inside `--output_path`.

## Build A Dataset From Materials Project XAS

The MP assembly script writes the same ASE DB structure used by the FDMNES path. It stores the unnormalized relative spectrum in `row.data["xanes"]`, tags absorber atoms, and stores the absolute reconstruction reference in `energy_origin_abs`. Physical `E0` is stored only when the source provides a real relative-energy reference. Pass `--edge` explicitly; the scripts do not assume K-edge when the source is ambiguous.

```bash
python src/data/assemble_mp_dataset.py --api_key YOUR_MP_API_KEY --output_path /path/to/output_dir --db_name mp_xanes_data.db --edge K --spectrum_type XANES
```

For the full Figshare archive from the MP paper, read the local JSON/TGZ directly instead of using the API. This is the preferred path for the published database because the K-edge JSON already contains `mp_id`, `xas_id`, `structure`, `edge`, `absorbing_atom`, and the full `(100, 6)` spectrum table. The script stores column 3 as the absorption target and shifts every spectrum onto a local zero-based energy grid by subtracting the minimum sampled absolute energy. That minimum absolute energy is written as `energy_origin_abs`. For K-edge rows, physical `E0` is also written as `median(absolute_energy - FEFF_relative_energy)`, so `E0` and `energy_origin_abs` are separate unless the first sampled grid point is exactly the edge. The L-edge release JSON uses `mp-id`/`name` metadata and stores each L2 or L3 record as absolute energy plus intensity. For those two-row records, the same local-origin convention is used and no physical `E0` is written. For local JSON archives with per-row edge labels, `--edge all` reads each row's own `edge` value. The ASE DB row also stores required `core_level`, display `edge`, `absorbing_element`, `absorbing_atom`, and atom tags marking the absorber site or sites:

```bash
python src/data/assemble_mp_dataset.py --input_json /path/to/xas.json.tgz --output_path /path/to/output_dir --db_name mp_xanes_data.db --edge K --spectrum_type XANES
python src/data/assemble_mp_dataset.py --input_json /path/to/L_XAS.json --output_path /path/to/output_dir --db_name mp_l_xanes_data.db --edge all --spectrum_type XANES
python src/data/assemble_mp_dataset.py --input_json /path/to/L_XAS.json --output_path /path/to/output_dir --db_name mp_l2_xanes_data.db --edge L2 --spectrum_type XANES
python src/data/assemble_mp_dataset.py --input_json /path/to/L_XAS.json --output_path /path/to/output_dir --db_name mp_l3_xanes_data.db --edge L3 --spectrum_type XANES
```

Useful options:

- `--elements Fe Cr Ni` restricts the absorbing elements queried.
- `--max_docs 100` limits the number of MP XAS documents for a smoke test.
- `--chunk_size 1000` controls MP API pagination size.
- If `absorbing_index` is absent in the MP record, all atoms with the absorbing element are tagged. This keeps averaged MP spectra as multi-absorber training examples.

For local Figshare records, the stored DB spectrum energy is always `absolute_energy - energy_origin_abs`, so mixed K/L training can learn spectra on a common local `[0, span]` grid. `model.pred_E0_target: "energy_origin"` predicts that local absolute offset; `model.pred_E0_target: "E0"` predicts the physical edge and requires finite `E0` on every row.

## Preprocess Graphs

Training can build the PyG cache automatically, but explicit preprocessing is recommended before large distributed runs. The default backend is PyG `OnDiskDataset`, which stores the processed graphs in a SQLite cache instead of loading the whole graph dataset into CPU memory:

```bash
python src/data/preprocess.py --db_path /path/to/mp_xanes_data.db --root /path/to/graph_cache_root --dataset_backend on_disk --rmax 5.0 --emin -5.0 --emax 45.0 --num_energy_points 180 --energy_grid_mode native --spectrum_normalization per_element --pred_E0_target energy_origin --core_level_to_id '{"K": 0, "L1": 1, "L2": 2, "L3": 3}' --preprocess
```

Core labels come from exactly one source. Use `core_level_key` for row-wise
labels in mixed-edge databases, or set `core_level_key: null` and provide a
constant `core_level` for a single-edge database. If both are set, the row-wise
key is used and must exist on every row.

If the raw ASE DB has no per-row core-level metadata but all rows belong to one
edge, provide it during preprocessing:

```bash
python src/data/preprocess.py --db_path /path/to/k_only.db --root /path/to/graph_cache_root --core_level K --core_level_key null --preprocess
```

For mixed-edge raw DBs that store labels under a different row key, point
preprocessing at that key:

```bash
python src/data/preprocess.py --db_path /path/to/mixed_edges.db --root /path/to/graph_cache_root --core_level_key edge --preprocess
```

The cache is written under `<root>/processed/`. When `model.pred_E0_target` is
`"energy_origin"`, the effective spectrum grid is `[0, emax - emin]`; the
absolute values of `emin` and `emax` only define the span. When the target is
`"E0"`, the grid is the usual E0-relative `[emin, emax]`. In native-grid
preprocessing, the effective `emin` and `emax` do not filter the dataset or
define each stored row grid; each row keeps its own energy bounds in
`data.energy`. They are still included in the cache filename because they
define the global model grid used during native-grid training and validation.
During native-grid training, the model is evaluated on that global grid and row
targets are masked outside their stored support. The trainer also counts support
on that same global grid using only the training split, not validation or the
full raw database. Those counts are saved in the checkpoint as
`energy_support_count_by_z_core`.

To train across multiple spectroscopic core levels, first inspect the raw ASE DB:

```bash
python src/data/scan_core_levels.py --db_path /path/to/mp_xanes_data.db --core_level_key core_level
```

Then set `data.preprocessing.core_level_to_id` in the config. Preprocessing
stores a strict graph-level `core_level` id, and the model uses it both on the
absorber node input and in the graph readout.

## Train

Edit `configs/config.yaml` so the model span and data block match the processed graph cache. For the current direct-readout, mixed-core workflow, the important fields look like:

```yaml
model:
  max_z: 100
  pred_E0: true
  pred_E0_target: "energy_origin" # use "E0" only when every graph has physical E0
  num_core_levels: 4
  core_level_emb_dim: 8
  emin: -5.0
  emax: 45.0
  num_energy_points: 180
  spectrum_readout: "direct" # "gaussian" predicts basis coefficients instead
  readout_moe_num_experts: 4

data:
  root: "/path/to/graph_cache_root"
  dataset_path: "processed/data_rmax5.0_native_emin0.0_emax50.0_e180_per_element_e0in_targetorigin_corelevel.db"
  preprocessing:
    enabled: false
    backend: "on_disk"
    on_disk_backend: "sqlite"
    r_max: 5.0
    energy_grid_mode: "native" # current template default is "fixed"; use "native" for masked variable-support training
    spectrum_normalization: "per_element" # current template default is "per_spectrum"; use this for shared element/core scales
    core_level_to_id:
      K: 0
      L1: 1
      L2: 2
      L3: 3
    e0_filter_range: null
    require_e0_in_grid: true
```

`model.max_z` must be at least the largest atomic number present in the graph cache. The current MP-scale config uses `100`, which covers the Z=93 and Z=94 rows present in the large cache. If `max_z` is too small, the atomic embedding lookup will fail on GPU with an index-out-of-bounds error.

After a processed cache exists, set `data.dataset_path` to either a `.pt`
in-memory cache or a `processed/...db` on-disk cache. Relative dataset and split
paths are resolved under `data.root`; absolute paths still work. The trainer
infers the dataset backend from the file extension. Keep raw database paths
under `data.preprocessing.db_path`, and leave that null for distributed training
unless you intentionally want training startup to build a missing cache from a
raw ASE database. The `data.preprocessing` block records the graph-building
settings used to create the cache and is also used when training must build a
cache because `data.dataset_path` is null.

For FDMNES data with wide spectra, use `spectrum_normalization: "edge_step"` and choose a wider energy grid such as `[-30, 100]`. For MP data with short windows, use `spectrum_normalization: "per_element"` and inspect coverage first:

```bash
python tests/audit_db.py --db /path/to/mp_xanes_data.db --target_emin -5.0 --target_emax 45.0 --max_rows 1000
```

For MP-style datasets with rare amplitude outliers, `per_spectrum` is the more shape-focused option:

```yaml
data:
  preprocessing:
    spectrum_normalization: "per_spectrum"
    spectrum_percentile: 99.0
    spectrum_max_after_normalization: 2.0
```

This divides each target by its own 99th-percentile intensity and rejects rows whose normalized maximum is above `2.0`, rather than clipping the spectrum.

The default model trains an absolute-origin prediction head and writes checkpoints that can place standalone predictions on an absolute energy axis:

```yaml
model:
  max_z: 100
  pred_E0: true
  pred_E0_target: "energy_origin"
```

For large-dataset tuning, create fixed train/validation index splits from the
processed on-disk cache instead of copying graph data:

```bash
python src/data/make_splits.py --cache-db /path/to/processed/data_rmax5.0_native_emin0.0_emax50.0_e180_per_element_e0in_targetorigin_corelevel.db --small-train-size 50000 --medium-train-size 150000 --val-tune-size 40000 --val-final-size 40000
```

The split builder stratifies by absorber-element/core-level label, atom-count quantile, and absolute-origin
quantile when possible, then falls back to that `(Z, core_level)` label for rare strata. The
small train split is a subset of the medium train split; `train_all` contains
every graph except `val_tune` and `val_final`, and the validation files are
disjoint from each other and from the training pool.

Then point training at `train_small.txt`, `train_medium.txt`, or
`train_all.txt` while keeping both validation files fixed:

```yaml
model:
  num_energy_points: 180

data:
  root: "/path/to/graph_cache_root"
  dataset_path: "processed/data_rmax5.0_native_emin0.0_emax50.0_e180_per_element_e0in_targetorigin_corelevel.db"
  train_indices_path: "processed/splits/data_rmax5.0_native_emin0.0_emax50.0_e180_per_element_e0in_targetorigin_corelevel_seed42/train_all.txt"
  val_indices_path: "processed/splits/data_rmax5.0_native_emin0.0_emax50.0_e180_per_element_e0in_targetorigin_corelevel_seed42/val_tune.txt"
  final_val_indices_path: "processed/splits/data_rmax5.0_native_emin0.0_emax50.0_e180_per_element_e0in_targetorigin_corelevel_seed42/val_final.txt"
```

`val_indices_path` is evaluated after every epoch and written to
`training.log`. `final_val_indices_path` is evaluated once after training stops,
using the best checkpoint when `training.save_path` exists.

The current training config uses an optimizer-step budget by default:

```yaml
training:
  number_of_steps: 50000
  warmup_steps: 5000
  fade_steps: 5000
  ema:
    enabled: true
    decay: 0.999
    start_step: null
    validate: true
```

Set `number_of_steps: null` to train by full epochs instead. When `number_of_steps`
is set, loss annealing uses `warmup_steps` and `fade_steps`; when it is null,
annealing uses `warmup_epochs` and `fade_epochs`.

When EMA is enabled, `start_step: null` starts the moving average after the
annealed loss reaches full strength. With `validate: true`, validation,
checkpoint selection, final validation, inference, and validation plots use the
EMA weights once initialized. The same checkpoint also stores the raw training
weights separately so `load_mode: "resume"` can continue the optimizer state
without replacing live weights by the averaged copy. EMA-enabled resume is
strict: the checkpoint must contain `ema_state_dict`; older non-EMA checkpoints
should be loaded with `ema.enabled: false` or used only as fine-tune seeds.

To fine-tune from a pretrained checkpoint, set `training.load_path` and switch
`training.load_mode` to `"finetune"`. In fine-tune mode, model weights are
initialized from the checkpoint, dataset-derived normalization/support buffers
are kept from the current training dataset, optimizer and scheduler state are
restarted, and only `training.trainable_modules` are trainable.

```yaml
training:
  load_path: "/path/to/pretrained_best_model.pt"
  load_mode: "finetune"
  trainable_modules: ["readout_moe"]
```

The default `load_mode: "resume"` is for continuing the same run and restores
optimizer, scheduler, epoch, step, and best-validation state.

Derivative losses can be normalized to a reference energy spacing so the same
regularization strengths remain comparable across grids:

```yaml
training:
  lambda_grad: 11.0
  lambda_lap: 8.0
```

By default, derivative losses are normalized against the `[-30, 100]` grid with
150 points, so these values have the same strength as the old tuned setup on
that reference grid. On other grids, the gradient loss is scaled by
`(dE / reference_dE)^2` and the
Laplacian loss by `(dE / reference_dE)^4`.

On A100-class GPUs, the default training config uses BF16 mixed precision. The current template leaves TF32 disabled because it was faster in local tests for this model, but the knob is explicit so it can be benchmarked per machine:

```yaml
training:
  mixed_precision: "bf16" # use "no" for full fp32 or "fp16" for fp16 AMP
  allow_tf32: false
```

The message-passing tensor product backend is controlled by the model config:

```yaml
model:
  equivariance_backend: "e3nn" # set to "cueq" to use cuEquivariance fused TP kernels
```

`cueq` keeps the same radial-weighted tensor product contract but requires the optional `requirements-cueq.txt` packages.

Training-time validation can use a different batch size and worker count from
training:

```yaml
inference:
  batch_size: null # validation batch size; null falls back to training.batch_size
  num_workers: null # validation workers; null falls back to data.num_workers
```

These values are per process/GPU. Validation is forward-only and clears gradient
tensors before running, so it can often use a larger batch size than training.
For example, if training uses `batch_size: 12`, try validation batches such as
`24` or `48` and benchmark the epoch walltime.

Single-process training:

```bash
python src/train.py --config configs/config.yaml
```

The current template sets `training.run_dir: "./"`, so relative artifacts are
written under the directory where training is launched. For HPC jobs, the
cleanest pattern is to create a run directory before submission, put or point
the config there, and set `training.run_dir` to that same path:

```yaml
training:
  run_dir: "/path/to/runs/run42"
```

If `training.run_dir` is null and `E3GNN_RUN_DIR` is not set, the trainer
creates the next available `<data.root>/runs/runN/` directory automatically.

Relative artifact paths in the `training` block are resolved inside the
selected run directory, so the default outputs are:

- `<run_dir>/best_model.pt`
- `<run_dir>/training.log`
- `<run_dir>/validation_plots/best_model_val_samples.png`
- `<run_dir>/config.yaml`

When W&B is enabled, its local files are also rooted in the current run
directory.

Multi-GPU training uses Accelerate:

```bash
accelerate launch src/train.py --config configs/config.yaml
```

For one node with four A100s, launch one process per GPU:

```bash
accelerate launch --num_processes 4 --num_machines 1 --mixed_precision bf16 --dynamo_backend no src/train.py --config configs/config.yaml
```

The trainer reads `training.mixed_precision` and `training.allow_tf32` from the YAML and passes them into PyTorch/Accelerate. The launcher's `--mixed_precision bf16` flag is still useful because `accelerate launch` does not inspect this repo's YAML before starting processes, so the flag keeps the launcher config explicit and avoids the "mixed_precision defaulted to no" warning.

On PBS, `select=1:ngpus=4` requests one node with four GPUs. In that case, use `--num_processes 4 --num_machines 1`. For two nodes with four GPUs per node, request `select=2:ngpus=4` and configure Accelerate for eight total processes across two machines.

For PBS stdout/stderr, create the run directory before submission and either
submit from that directory or pass it explicitly to PBS:

```bash
qsub -o /path/to/runs/run42/pbs.o -e /path/to/runs/run42/pbs.e train.pbs
```

The PBS path must be known before submission because `#PBS` directives are
handled before the shell runs. Once `training.run_dir` points at the same
folder, `best_model.pt`, `training.log`, validation plots, W&B local files, and
the PBS logs all land together.

If you submit from the run directory and use `training.run_dir: "./"`, either
keep a `config.yaml` in that run directory and launch with
`--config "$PBS_O_WORKDIR/config.yaml"`, or pass an absolute path to the repo
config file.

Notes:

- `src/train.py` currently accepts a config file path through `--config`; ordinary Hydra CLI overrides are not wired through this wrapper.
- `training.batch_size` is per process/GPU. With four GPUs and `batch_size: 12`, each optimizer update sees a global batch of 48 graphs after all ranks finish their local batch.
- `inference.batch_size` controls the validation loaders used after each epoch and for the final validation set. It falls back to `training.batch_size` when null.
- `inference.num_workers` controls validation DataLoader workers per process. It falls back to `data.num_workers` when null.
- With `data.preprocessing.energy_grid_mode: "fixed"`, `model.emin`, `model.emax`, and `model.num_energy_points` define the shared active spectrum grid used for training.
- With `data.preprocessing.energy_grid_mode: "native"`, `model.num_energy_points` defines each row's processed length, while the effective model grid defines the global prediction grid used during training and validation. For `pred_E0_target: "energy_origin"`, that effective grid is `[0, model.emax - model.emin]`.
- `model.spectrum_readout: "gaussian"` predicts basis coefficients and evaluates them on the active prediction grid. `model.spectrum_readout: "direct"` predicts one intensity per processed energy bin; derivative losses use the same active prediction grid.
- With `energy_grid_mode: "native"`, native targets are interpolated onto the global model grid during training and validation, and bins outside each sample's real energy support are masked out of the spectrum, gradient, and Laplacian losses. Fixed mode does not use this mask because every target already covers the shared grid.
- Direct-readout checkpoints are tied to their processed bin count and configured relative-energy span for standalone inference.
- Set `training.number_of_steps` to stop by optimizer updates instead of full epochs.
- `training.ema` controls exponential moving average checkpoints; when active, `model_state_dict` stores the selected inference weights and `raw_model_state_dict` is kept for exact training resume.
- `data.num_workers` is DataLoader workers per training process. With four GPU processes and `num_workers: 1`, the job creates four DataLoader workers. `num_workers: 0` loads inside each rank process with no background prefetch.
- `training.save_path` defaults to `best_model.pt`, resolved inside the current run directory unless an absolute path is provided.
- `training.load_path` defaults to exact continuation with `load_mode: "resume"`; set `load_mode: "finetune"` with `trainable_modules: ["readout_moe"]` for readout-only fine-tuning.
- `training.log_path` defaults to `training.log`, resolved inside the current run directory unless an absolute path is provided.
- `training.num_val_samples` controls the validation plot generated after training.
- `training.mixed_precision` is passed to Hugging Face Accelerate; `training.allow_tf32` sets PyTorch's process-wide CUDA TF32 backend flags.
- W&B is disabled by default with `wandb.mode: "disabled"`.
- `Accelerator` handles device placement, distributed data loading, gradient synchronization, metric reduction, and main-process checkpoint/plot writing.
- For full MP-scale training, point `data.dataset_path` at a processed `.db` cache and preprocess once before launching multiple GPU processes. Use `.pt` caches only for small in-memory datasets.
- On shared HPC nodes, set CPU math-library thread counts low before a multi-GPU launch if you see `libgomp: Thread creation failed`, for example `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, and `BLIS_NUM_THREADS=1`.

## Inference And Plot Axes

Inference behavior is controlled by the `inference` block saved in the checkpoint:

```yaml
inference:
  energy_axis: "absolute" # "relative" or "absolute"
  e0_source: "predicted"  # "predicted" or "stored"
  batch_size: null        # validation batch size per process
  num_workers: null       # validation workers per process
```

By default, absolute-axis inference uses the model-predicted scalar selected by `model.pred_E0_target`. For DB inference, set `e0_source: "stored"` to use the matching attached row scalar: `E0` for E0-target checkpoints, or `energy_origin_abs` for energy-origin checkpoints. The inference config accepts only `"predicted"` or `"stored"`. If `"stored"` is requested and the sample lacks the required scalar, inference raises and asks you to use a checkpoint trained with `model.pred_E0: true` or switch to a relative energy axis.

For standalone structure inference there is no stored row scalar, so absolute-axis inference requires `model.pred_E0: true`. If the checkpoint does not provide a predicted scalar origin, inference raises instead of falling back to external edge references. If `energy_axis: "relative"`, outputs stay on the active prediction grid.

For checkpoints trained with `data.preprocessing.energy_grid_mode: "native"`, inference uses the checkpoint's global `model.emin` to `model.emax` grid by default for both Gaussian and direct readouts. Predictions are masked with the checkpoint's training-split `energy_support_count_by_z_core`; unsupported bins are written as `NaN`, and DB `.npz` outputs also include `energy_support_count` and `energy_support_mask`. You can pass an explicit output grid with `--emin` and `--emax`; the requested range must fall inside the checkpoint's configured span. Support counts are then mapped from the checkpoint grid to the requested grid by nearest bin. Use `--de` to choose an approximate energy spacing, or `--num_energy_points` to force an exact output length. Direct readout remains tied to the checkpoint's processed bin count and configured span.

The checkpoint also stores `spectrum_normalization`, and `load_model()` attaches it to the model as `model.spectrum_normalization`. For `per_element` checkpoints, the per-`(Z, core_level)` spectrum scales are stored as model buffers; validation plots can display those shared-scale targets in raw absorption units while reporting normalized-space MSE. For `per_spectrum` processed graph samples, the per-graph scale is stored as `data.spectrum_scale`, but validation plots stay in the normalized shape units used by the loss so each spectrum remains order-one after its percentile scaling. Standalone structure inference has no known per-spectrum target scale, so predictions remain in normalized shape units unless you apply an external scale. Database inference uses the checkpoint normalization when preparing comparison targets, so `edge_step` checkpoints are compared against edge-step-normalized targets, `per_spectrum` checkpoints are compared against per-spectrum percentile-normalized targets, and `per_element` / `none` checkpoints are plotted in raw absorption units.

Single structure prediction:

```bash
python src/inference.py --checkpoint best_model.pt --structure structure.cif --absorber_z 26 --core_level K --output prediction.png
```

For a native-grid checkpoint, choose the standalone output range explicitly:

```bash
python src/inference.py --checkpoint best_model.pt --structure structure.cif --absorber_z 26 --core_level K --emin 0.0 --emax 50.0 --de 0.56 --output prediction.png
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

Activate the environment before running tests or helper scripts:

```bash
conda activate gnn_env
```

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

The current default spectrum readout predicts one intensity per processed energy bin from absorber-centered invariant features. Set `model.spectrum_readout: "gaussian"` to instead predict spectral basis coefficients:

```text
spectrum(E) = sum_k coeff_k * basis_k(E)
```

The Gaussian basis is a set of fixed-width Gaussian groups with learnable centers, optionally augmented with a learnable sigmoid-like background term. The training objective is the same in both readout modes:

```text
L = MSE(y_pred, y_true)
  + lambda_grad * MSE(dy_pred/dE, dy_true/dE)
  + lambda_lap  * MSE(d2y_pred/dE2, d2y_true/dE2)
  + lambda_e0   * L1(scalar_pred, scalar_true)
```

`pred_E0` is enabled by default so standalone structures can be placed on an absolute energy axis without using external edge references. `model.pred_E0_target` selects whether the scalar is physical `E0` or `energy_origin_abs`. DB inference can still use attached `energy_origin_abs` values by setting `inference.e0_source: "stored"`.
