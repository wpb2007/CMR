# CMR: Content-Anchored Selective Memory Retrieval

Reference implementation for the paper *CMR: Content-Anchored Selective
Memory Retrieval for Long-Sequence Recommendation* (WSDM 2027 DeepSearch
workshop submission).

CMR splits a long interaction history into a short **context window**
(the most recent `R` items, read by the sequence encoder) and an earlier
**memory bank** (at most `B` items). Each prediction reads the bank into
one memory vector and fuses it with the window query through a learned
scalar gate:

```
m      = sum_j w_j * e_{b_j}                       (readout)
score(i) = (q . e_i + g * m . e_i) / T             (scoring)
g      = sigmoid(theta_g) in (0, 1)                (memory gate)
```

The readout strategies differ only in the rule for the weights `w`, so
the paper can separate the gain of *reading more* from the gain of
*choosing better*.

## What is in this artifact

| path | contents |
|---|---|
| `mlmemory/model.py` | the model used in the paper: causal SASRec encoder, retrieval module, learnable scalar gate (`gate_init`, optional `gate_frozen`, optional per-item `adaptive_gate`) |
| `mlmemory/retrieval.py` | the five readout rules (`none`, `random`, `recency`, `sim`, `content`) |
| `mlmemory/content.py` | frozen content bases: item2vec (i2v), PPMI co-occurrence (i2i), LLM2Vec text table, seeded random projection |
| `mlmemory/baselines.py` | baseline sequence models, including the six reported in the main table (SASRec, BERT4Rec, SRGNN, SimGCL, STOSA, SINE) plus the further encoders used during development |
| `mlmemory/data.py` | LCF data loading and history splitting |
| `mlmemory/metrics.py` | batched HR@K / NDCG@K / MRR@K with per-sample arrays for the paired tests |
| `mlmemory/model_v2.py` | internal variant kept for reference; **the paper uses `model.py`** |
| `scripts/` | experiment drivers: main-table / P160 protocol runs (`p160_yelp.py`, `retrain_p160_books.py`), parameter and ablation sweeps (`abl_v3.py`, `ablate_modules.py`, `internal_sweep.py`), frozen-basis builders (`build_i2i_basis.py`, `build_item2vec.py`), and the paired-significance / Holm-correction tests (`significance.py`, `verify_sig_B_holm.py`) |

The frozen basis tensors and the dataset files are not part of this
artifact. The `scripts/` drivers and the `mlmemory` package are the
reference for the equations above; the two adapted variants of the
main table (linear pooling and input augmentation) are built on the
same encoder inside the drivers, so they are described in the paper
rather than shipped as separate model files.

## Paper names to code names

| paper | code |
|---|---|
| `none` (window-only) | `strategy="none"` |
| `uniform` (more-information control) | `strategy="random"` (uniform weights over the bank) |
| `sim` (query softmax over learned ID embeddings) | `strategy="sim"` |
| `content-rand` (random-projection basis) | `strategy="content"` with the seeded random-projection basis |
| `content-i2i` (PPMI co-occurrence spectral basis) | `strategy="content"` with `content_i2i.pt` |
| `content-i2v` (skip-gram item2vec basis) | `strategy="content"` with `content_i2v.pt` |

`mlmemory/content.py` resolves a basis in the order i2v, i2i, LLM2Vec,
random, and both reference files are frozen before training, so the
basis carries no trainable in-domain parameter.

## Settings reported in the paper

Main runs (P160 protocol): `R=10`, `B=256`, gate logit initialized at
`0.73` (`gate_init=0.73` in the code), up to 160 epochs with
validation-driven early stopping, two seeds per dataset trained from
scratch, learning rate `5e-4`, loss temperature `T=0.2`, batch `1024`.
The focused figure-2 run uses the same budget with `B=512`, `T=0.2` and
three seeds. The sweeps and ablations (Tables 3-4) use the Books H
base: `R=10`, `B=256`, `gate_init=0.9` (gate logit 0.9), `T=0.3`, the
reference score `0.0351`. All drivers are under `scripts/`; see in particular
`p160_yelp.py`, `retrain_p160_books.py`, `abl_v3.py` /
`ablate_modules.py` (Table 4 rows), and `internal_sweep.py` /
`param_gap.py` (Table 3 rows).

## Data

Amazon Books and Yelp18 check-ins follow the user-level
leave-consecutive-feedback (LCF) protocol: each user's history is
sliced into consecutive training / validation / test prefixes, so no
interaction crosses a split, and validation and test users are split
by user-index parity (the split files follow this protocol:
`train.txt` / `test.txt` lines share no user). Item identifiers are
offset by +1, with index 0 reserved for padding. Frozen content bases
(`content_i2i.pt`, `content_i2v.pt`, `content.pt`) are pre-computed
offline from the training split only, row-normalized with row 0
zeroed, and are loaded as-is by
`mlmemory.content.content_basis_for_domain`; they carry no trainable
in-domain parameter and are what makes a catalog change cost only
their rebuilding. The basis tensors and the LCF split files are not
shipped in this artifact; rebuild the bases with
`scripts/build_i2i_basis.py` / `scripts/build_item2vec.py` and point
`mlmemory.data.DATASETS` at the split files.

## Reproducing a run

`mlmemory` is the model library; `scripts/` holds the actual drivers.
A minimal run is: load a domain with `mlmemory.data.load_all`, build
the model with `MemorySASRec(vocab, strategy=..., gate_init=...,
content_features=...)` from `mlmemory.model`, then train with the
cross-entropy over the full vocabulary (`next_item_loss`) and score
with `multi_k_metrics` from `mlmemory.metrics`. For the exact
P160-protocol runs and paired significance tests reported in the
paper, run `python -m scripts.p160_yelp` and
`python -m scripts.retrain_p160_books` respectively; the frozen content
bases referenced by these drivers can be rebuilt from the training
split with `build_i2i_basis.py` / `build_item2vec.py` (seeded,
deterministic), or supplied as any `(vocab, c_dim)` float tensor via
`content_features`.
