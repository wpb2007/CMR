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

| file | contents |
|---|---|
| `mlmemory/model.py` | the model used in the paper: causal SASRec encoder, retrieval module, learnable scalar gate (`gate_init`, optional `gate_frozen`, optional per-item `adaptive_gate`) |
| `mlmemory/retrieval.py` | the five readout rules (`none`, `random`, `recency`, `sim`, `content`) |
| `mlmemory/content.py` | frozen content bases: item2vec (i2v), PPMI co-occurrence (i2i), LLM2Vec text table, seeded random projection |
| `mlmemory/baselines.py` | baseline sequence models, including the six reported in the main table (SASRec, BERT4Rec, SRGNN, SimGCL, STOSA, SINE) plus the further encoders used during development |
| `mlmemory/data.py` | LCF data loading and history splitting |
| `mlmemory/metrics.py` | batched HR@K / NDCG@K / MRR@K with per-sample arrays for the paired tests |
| `mlmemory/model_v2.py` | internal variant kept for reference; **the paper uses `model.py`** |

The experiment drivers, the frozen basis tensors and the dataset files
are not part of this artifact. The package is self-contained Python and
is meant to be read as the reference for the equations above. The two
adapted variants of the main table (linear pooling and input
augmentation) are built on the same encoder inside the drivers, so they
are described in the paper rather than shipped here.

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

Main runs: `R=10`, `B=256`, gate initialized at `0.73`, up to 160 epochs
with validation-driven early stopping, two seeds per dataset, learning
rate `5e-4`, batch `1024`, loss temperature `T=0.2`. The focused figure-2
run uses the same budget with `B=512`, `T=0.2` and three seeds. The
sweeps and ablations use the Books H base with `R=10`, `B=256`, gate
`0.9`, `T=0.3`.

## Reproducing a single configuration

`mlmemory` is a library; the drivers live outside this artifact. A run
consists of loading a domain with `mlmemory.data.load_all`, building the
model with `MemorySASRec(vocab, strategy=..., gate_init=...,
content_features=...)` from `mlmemory.model`, and training with the
cross-entropy of the paper over the full vocabulary. Any frozen basis is
passed as a `(vocab, c_dim)` float tensor through `content_features`.

## Data

Amazon Books and Yelp18 check-ins follow the leave-consecutive-feedback
protocol of the LCF collections published under `reczoo` on Hugging
Face (`AmazonBooks_m1`, `Yelp18_m1`). Item identifiers are shifted by one
on load, with index 0 reserved for padding.
