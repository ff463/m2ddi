# Registered sources and versions

This file distinguishes facts verified from public upstream code from assumptions needed because
the M2DDI anonymous repository expired with zero files.

## DDI and KG release

Use **EmerGNN v1.0.0**, commit `d33bb97a96cb77e2aa9ded44307674dd5e8ef78b`:

- Repository: <https://github.com/LARS-research/EmerGNN>
- Original README archive names: `data-DB.zip` and `data-TS.zip`
- Accessible archival bundle: Zenodo record `10016715`, file `DDI-data.zip`
- Downloaded archive location: `E:/M2DDI-data/raw/emergnn/DDI-data.zip`
- Downloaded archive MD5: `51F92E5A1CFBF745D82F32087F830E76`
- The official README states that S0 is inherited from SumGNN and that S1/S2 were created by the
  EmerGNN authors.
- Each archive contains `S0_*`, `S1_*`, and `S2_*` folders with `train/valid/test_ddi.txt` and
  `train/valid/test_KG.txt` files. Do not regenerate these splits when targeting paper numbers.
- DrugBank files are an 86-class task. TWOSIDES files contain 200-bit label vectors and a
  positive/negative indicator.
- `scripts/bootstrap_emergnn_data.py` writes split inventory, SHA-256 provenance, and crosswalk/ATC
  skeleton files under `E:/M2DDI-data/interim/emergnn`.
- DrugBank S1 official splits include a small number of evaluated pairs with zero train-seen
  endpoints; these are recorded in `identity_audit.violations` instead of being silently removed.

The KG used for reproduction is therefore the biomedical network shipped in these two archives,
not an independently downloaded current Hetionet snapshot. A current snapshot would change entity
coverage, relation IDs, paths, and scores.

## Structure encoder

Use GraphMVP commit `80c42aff21ece462c951cfda110f8eaf866aea0c` through MoleculeSTM's
official graph wrapper:

- Repository: <https://github.com/chao1224/GraphMVP>
- Variant: `GraphMVP_G/model.pth`
- Five GIN layers, hidden size 300, JK `last`, mean graph pooling.
- MoleculeSTM `mol2latent_model.pth` maps the 300-d graph representation to 256 dimensions.
- RDKit graph conversion is `MoleculeSTM.datasets.utils.mol_to_graph_data_obj_simple`.

Do not use a generic PyG molecule converter. Its atom/bond categorical encoding can differ from the
OGB encoders expected by the checkpoint.

## Text encoder conflict

The public MoleculeSTM implementation at commit
`3cd986a1305eb9b07c57360417ddfa978cdcca72` supports only:

```text
allenai/scibert_scivocab_uncased -> pooler_output -> text2latent_model.pth -> 256-d
```

The M2DDI paper instead states BioMedBERT. The registered paper profile uses:

```text
microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext
```

but it deliberately refuses to load the public SciBERT `text2latent_model.pth`. Transformer hidden
sizes happen to match, but the representation spaces do not. Exact paper-profile encoding requires
the authors' BioMedBERT-aligned projection checkpoint, which is not publicly available.

Consequently results must be labelled as one of:

- `paper`: blocked until the BioMedBERT-aligned projection is obtained;
- `official_moleculestm`: fully public SciBERT/GraphMVP/MoleculeSTM encoding;
- `random_projection`: diagnostic only and never reported as a reproduction result.

## Drug metadata and licensing

The EmerGNN archives provide integer IDs and Morgan features, but M2DDI additionally needs SMILES,
functional text and ATC codes. Build a user-local crosswalk with columns:

```text
source_id,canonical_id,drugbank_id,pubchem_cid,name,smiles
```

and a text/ATC table obtained from the licensed DrugBank export. DrugBank data must not be committed
or redistributed. PubChem can fill missing structures, but changing structure sources must be
recorded per drug in the crosswalk.

Functional text should be built from a fixed template and stored before encoding, for example:

```text
Description: ... [SEP] Indication: ... [SEP] Pharmacodynamics: ... [SEP] Mechanism: ...
```

The paper does not disclose its exact field template. This remains a numerical-reproduction blocker
and must be reported, not guessed silently.
