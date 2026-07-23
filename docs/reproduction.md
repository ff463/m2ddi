# Reproduction protocol

## 1. What counts as a correct reproduction

Report two result tracks separately:

1. **Architecture reproduction:** same inputs, dimensions, expert counts, routing, losses, and
   S0/S1/S2 evaluation protocol described in the paper.
2. **Numerical reproduction:** same dataset versions, KG snapshot, text fields, pretrained encoder
   checkpoints, random splits, negative sampling, and metrics.

The first is implementable from the paper. The second cannot be claimed until every data snapshot
and underspecified choice below is identified. Record all resolved choices in the experiment config.

## 2. Data inventory

| Artifact | Required fields | Likely source | Notes |
|---|---|---|---|
| DrugBank DDI | drug A, drug B, one of 86 labels | DrugBank-derived EmerGNN data | DrugBank is licensed; do not redistribute |
| TWOSIDES DDI | drug A, drug B, 200-bit label vector | TWOSIDES/Decagon preprocessing | Preserve multi-label pairs |
| Molecular structure | canonical SMILES or molecular graph per drug | DrugBank, PubChem | Save canonicalization tool/version |
| Functional text | description, indication, mechanism/targets | DrugBank or matching source | Exact fields materially affect results |
| ATC hierarchy | all ATC codes per drug, expanded to five levels | DrugBank/WHO ATC mapping | Keep multiple codes; use missing token |
| Biomedical KG | typed entity edges including mapped drug nodes | Hetionet/BioKG candidate | Paper does not fix an exact snapshot |
| ID maps | dataset ID to SMILES/text/ATC/KG entity | constructed | Log unmatched and duplicate mappings |
| Frozen features | 256-d structure and text vectors per drug | GraphMVP + MoleculeSTM | Cache checkpoint hashes |

Recommended raw layout (ignored by Git):

```text
data/raw/
  drugbank/
  twosides/
  molecules/
  text/
  atc/
  kg/
data/interim/
  id_map.tsv
  rejected_rows.tsv
  split_manifests/
data/processed/{dataset}/{s0|s1|s2}/
  train.pt
  valid.pt
  test.pt
  metadata.json
```

## 3. Split before feature construction

- **S0:** interactions are divided into train/validation/test; both endpoint drugs may occur in
  training.
- **S1:** each evaluated pair contains one seen drug and one held-out drug.
- **S2:** both drugs in each evaluated pair are held out from training.

Split drug identities first for S1/S2, then derive interaction splits. Do not randomly split edges
and call the result inductive. Remove test DDI edges and label-derived text/KG facts before feature
or subgraph construction. Save exact drug and pair lists plus the RNG seed.

Run at least five seeds and report mean and standard deviation. Hyperparameters must be selected on
validation data only.

## 4. Preprocessing order

1. Normalize all drug identifiers and build a provenance-bearing ID map.
2. Canonicalize SMILES with a pinned RDKit version. Reject salts/invalid records using a documented
   policy rather than silently changing them.
3. Assemble functional text using a fixed field template and maximum token length.
4. Expand every ATC code to the configured hierarchy depth. Preserve all codes for a drug.
5. Map drug IDs to KG entities, add inverse relations only if recorded in metadata, and remove DDI
   target edges that leak labels.
6. Create S0/S1/S2 manifests.
7. Run frozen GraphMVP and BioMedBERT/MoleculeSTM encoders once and cache 256-d vectors.
8. For every drug pair, build the directed path subgraph with maximum depth 3. If reproducing the
   appendix algorithm literally, retain beam width 5 in each direction.
9. Pad graphs and ATC code arrays, then save each split using the tensor contract below.

## 5. Processed tensor contract

Each `*.pt` is a dictionary whose first dimension is the number of pairs:

```python
{
    "structural_pair": FloatTensor[num_pairs, 512],
    "functional_pair": FloatTensor[num_pairs, 512],
    "atc_codes": LongTensor[num_pairs, 2, max_codes, 5],  # -1 is missing/padding
    "graph": {
        "endpoint_features": FloatTensor[num_pairs, 2, 1024],  # EmerGNN Morgan fingerprints
        "edge_index": LongTensor[num_pairs, 2, max_edges],
        "edge_type": LongTensor[num_pairs, max_edges],
        "edge_mask": FloatTensor[num_pairs, max_edges],
        "source": LongTensor[num_pairs],
        "target": LongTensor[num_pairs],
    },
    "labels": LongTensor[num_pairs],                    # DrugBank
    # or FloatTensor[num_pairs, 200]                    # TWOSIDES
}
```

The current loader assumes a split is small enough to load into memory. For a full KG experiment,
replace it with sharded memory-mapped storage without changing the model interface.

## 6. Training

Paper defaults are encoded in `configs/base.yaml`: embedding 256, hidden 128, ATC 128, expert
counts 4/4/1, Top-K 5, path depth 3, dropout 0.3, Adam, 100 epochs, and balancing step `1e-3`.

Use cross-entropy on raw logits for DrugBank and BCE-with-logits for TWOSIDES. During training,
the balancing bias is updated outside autograd from batch routing frequencies. Select experts with
`g + b`, but weight selected expert outputs using the unmodified gate scores `g`, as in the paper.

Do not tune on the test split. Save the best validation checkpoint and the split manifest/hash with
every run.

## 7. Evaluation

At minimum reproduce the paper's principal metrics and add confidence intervals:

- DrugBank: accuracy, macro-F1, Cohen's kappa, macro AUROC/AUPRC where defined.
- TWOSIDES: micro/macro F1, ROC-AUC, PR-AUC and per-label support.
- S0, S1 and S2 separately.
- missing-text, missing-KG and missing-ATC robustness curves.
- expert selection frequency by modality and label/mechanism group.

Include static concatenation, late ensemble, structure-only, text-only and KG-only baselines using
the same splits and features. Otherwise improvement cannot be attributed to dynamic routing.

## 8. Underspecified choices to resolve experimentally

- The paper does not publish `d_query`. This implementation projects the 1024-d concatenated pair
  feature to configurable `query_dim=256` before matching expert embeddings.
- The precise GraphMVP and MoleculeSTM checkpoints and text field template are unspecified.
- The exact KG snapshot, relation vocabulary, inverse-edge policy and node initialization are
  unspecified.
- Concatenating `(drug_i, drug_j)` is order-sensitive. Test fixed canonical ordering versus averaging
  predictions for both directions; report the selected convention.
- The main text says all paths of length <=3, while the appendix uses top-5 beam paths. Treat these
  as two registered variants.
- The exact two-layer MLP widths/activations are not fully stated. This implementation uses
  `input -> 128 -> output`, ReLU and dropout.
- The paper says pretrained encoders are frozen but also calls training end-to-end. Here, frozen
  feature encoders are outside task training; projection/fusion/expert/classifier parameters train.

## 9. Verification gates

Before comparing headline numbers:

1. Unit tests pass and every expert output is 128-d.
2. Selected weights sum to one and exactly five experts are selected.
3. The balancing bias has no gradient and changes only from routing frequency.
4. Reversing a pair follows the registered order policy.
5. No held-out DDI label edge is reachable through leaked KG/text fields.
6. Cached encoder checkpoint, raw data, split and config hashes are stored in `metadata.json`.
7. A small subset can overfit; failure here indicates a pipeline/model bug.
8. All baselines use identical pair splits and input caches.
