# M2DDI Reproduction

Independent reproduction of **M2DDI: A Unified Framework for Dynamic Multimodal Fusion in
Drug-Drug Interaction Prediction** (ICLR 2026 submission). No official public implementation was
available when this repository was created.

The repository currently contains a runnable implementation of the paper's fusion model:

- four structural two-layer MLP experts;
- four functional two-layer MLP experts;
- one bidirectional flow-based relational GNN expert;
- learnable hierarchical ATC encoding;
- prior-enhanced dual-path gating and Top-K routing;
- auxiliary-loss-free expert balancing;
- DrugBank multiclass and TWOSIDES multilabel losses.

The frozen GraphMVP and BioMedBERT/MoleculeSTM feature extraction pipelines are intentionally
separate from task training. This matches the paper and makes cached features auditable.

## Quick start

```powershell
python -m venv E:\M2DDI-env
E:\M2DDI-env\Scripts\Activate.ps1
$env:PIP_CACHE_DIR = "E:\pip-cache"
$env:TEMP = "E:\pip-tmp"
$env:TMP = "E:\pip-tmp"
pip install -e ".[dev]"
python -m m2ddi.smoke
pytest
```

The development environment used for this checkout is `E:\M2DDI-env`; dependencies and pip
downloads are kept off the C drive.

For processed real data:

```powershell
$env:PYTHONPATH = "E:\M2DDI\src"
python scripts\bootstrap_emergnn_data.py `
  --emergnn-root E:\M2DDI-third-party\EmerGNN `
  --output E:\M2DDI-data\interim\emergnn `
  --download-archive E:\M2DDI-data\raw\emergnn\DDI-data.zip

python -m m2ddi.train --config configs/base.yaml --data-dir data/processed/drugbank/s0
```

The bootstrap step audits the official EmerGNN splits and writes editable crosswalk/ATC skeletons
under `E:\M2DDI-data\interim\emergnn`. Full tensor preprocessing still requires licensed or
otherwise provenance-cleared SMILES/text/ATC tables plus frozen GraphMVP/MoleculeSTM feature caches.

See [docs/reproduction.md](docs/reproduction.md) for the data inventory, preprocessing order,
split protocol, verification gates, and unresolved paper ambiguities.
The exact registered upstream versions and the BioMedBERT/MoleculeSTM incompatibility are recorded
in [docs/data_sources.md](docs/data_sources.md).

## Status

This is a clean-room reproduction, not an official implementation. The fusion architecture is
runnable; dataset acquisition and upstream pretrained feature extraction still require the original
data providers and their licenses. Do not commit DrugBank data or credentials to this repository.
