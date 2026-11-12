"""
Unified data layer for memory-augmented sequential recommendation.

Supports three domains, all in LCF (leave-consecutive-feedback) style:

  ml-1m        MovieLens-1M, JSON: list of per-user item lists
               (train = full history, val/test = held-out sequences;
                evaluation target = first item of the held-out split)
  amazon_books Amazon Reviews 2014 (Books), LCF txt:
               train.txt "user i1 i2 ...", test.txt "user j" (one target each)
  yelp18       Yelp 2018 (check-ins/interactions), same LCF txt format

Domain-agnostic story: the memory bank holds an agent's/user's *older*
interactions (from any domain) while a short context window is fed to the
sequence encoder.  The retrieval strategies in retrieval.py are
domain-agnostic; they only consume (a) a content-agnostic item embedding
and (b) an optional content-side vector, so the same module works on
movies, books, check-ins, ... — which is the generalizability claim
the paper makes.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class DataConfig:
    domain: str = "ml-1m"              # one of the keys of DATASETS
    recent_len: int = 20               # context window R
    bank_max: int = 256                # memory bank capacity B
    n_train_targets: int = 8           # sampled next-item objectives per user
    min_hist_len: int = 10             # drop users with shorter history
    # domain-specific paths; ml-1m uses json, the LCF txt sets use txt
    data_dir: str | None = None
    lcf_train: str | None = None
    lcf_test: str | None = None

    def resolved_dir(self) -> str:
        return self.data_dir or DATASETS[self.domain]["data_dir"]


DATASETS: dict[str, dict] = {
    "ml-1m": {
        "data_dir": "data/ml-1m",
        "kind": "json",
        "description": "MovieLens-1M: 6,022 users, ~3,043 items",
    },
    "amazon_books": {
        "data_dir": "data/amazon_books",
        "kind": "lcf-txt",
        "description": "Amazon Reviews 2014 Books: 52,639 users, ~91k items",
    },
    "yelp18": {
        "data_dir": "data/yelp18",
        "kind": "lcf-txt",
        "description": "Yelp18: 31,668 users, ~38k items",
    },
    "mind": {
        "data_dir": "data/mind",
        "kind": "mind-pt",
        "description": ("MIND-small news: 94,057 users, 65,238 items; "
                        "frozen LLM2Vec semantic table (65,239 x 4096)"),
    },
}


# ---------------------------------------------------------------------------
# loaders
# ---------------------------------------------------------------------------

def _load_json_users(path: Path) -> list[list[int]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_lcf_txt(path: Path, key: bool = False):
    """LCF txt: 'user i1 i2 ...' per line.

    key=False -> list of per-user item lists, in file order (user id order)
    key=True  -> dict {user_id(int): item list}
    """
    out: list[list[int]] = []
    keyed: dict[int, list[int]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue
            uid = int(parts[0])
            items = [int(x) for x in parts[1:]]
            if not items:
                continue
            out.append(items)
            keyed[uid] = items
    return keyed if key else out


def _load_lcf_test(path: Path, key: bool = False):
    """LCF test.txt: 'user j' (or 'user j1 j2') per line -> targets."""
    return _load_lcf_txt(path, key=key)


def load_domain(cfg: DataConfig):
    """Return (train_users, val_targets, test_targets, vocab_size).

    ml-1m:    val/test targets are the per-user held-out sequences from
              val.json / test.json (aligned by user index).
    lcf-txt:  only a test split exists, so we split test users by index
              into two disjoint halves: even-indexed users serve as the
              validation split for model selection, odd-indexed users
              are the held-out test split.  Slots of the other half are
              None so split_history stays index-aligned and simply skips
              them.  This keeps model selection blind to the test users.
    """
    d = DATASETS[cfg.domain]
    p = Path(d["data_dir"])
    if d["kind"] == "json":
        train_users = _load_json_users(p / "train.json")
        val_users = _load_json_users(p / "val.json")
        test_users = _load_json_users(p / "test.json")
        assert len(train_users) == len(val_users) == len(test_users)
    else:
        # LCF txt: align by user id (train/test are NOT index-aligned;
        # some test users have no train history and are dropped).
        train_by_uid = _load_lcf_txt(p / "train.txt", key=True)
        test_by_uid = _load_lcf_test(p / "test.txt", key=True)
        common = [u for u in sorted(train_by_uid) if u in test_by_uid]
        # split the common users by index parity: even -> val, odd -> test
        # so that model selection (val) stays blind to the test users
        train_users = [train_by_uid[u] for u in common]
        val_users = [test_by_uid[u] if i % 2 == 0 else None
                     for i, u in enumerate(common)]
        test_users = [test_by_uid[u] if i % 2 == 1 else None
                      for i, u in enumerate(common)]
        print(f"[data:{cfg.domain}] common users={len(common)} "
              f"(train-only dropped: {len(train_by_uid) - len(common)})",
              flush=True)
    vocab = max(max(max(u) for u in train_users),
                max(max(u) for u in [x for x in (val_users + test_users)
                                     if x is not None])) + 1
    return train_users, val_users, test_users, vocab


# ---------------------------------------------------------------------------
# sample construction (domain-agnostic)
# ---------------------------------------------------------------------------

class TrainSample:
    """One (input -> target) objective.

    context: LongTensor[R], right-padded, 0 = padding (recent items)
    bank   : LongTensor[B], left-padded, real items at the right, 0 = padding
    target : int
    """
    __slots__ = ("context", "bank", "bank_mask", "target")

    def __init__(self, context, bank, bank_mask, target):
        self.context = context
        self.bank = bank
        self.bank_mask = bank_mask
        self.target = target


def _pad(items, length):
    items = list(items)
    if len(items) < length:
        items = [0] * (length - len(items)) + items
    return items[-length:]


def make_train_dataset(train_users, cfg: DataConfig, rng: np.random.Generator):
    """Sampled next-item objectives over prefixes of the training history."""
    users = [u for u in train_users if len(u) > cfg.min_hist_len]
    samples = []
    for u in users:
        lo, hi = cfg.min_hist_len, len(u)
        n = min(cfg.n_train_targets, hi - lo)
        if n <= 0:
            continue
        ts = rng.choice(np.arange(lo, hi), size=n, replace=False)
        for t in ts:
            prefix = u[:t]
            ctx = _pad(prefix[-cfg.recent_len:], cfg.recent_len)
            older = prefix[:-cfg.recent_len] if len(prefix) > cfg.recent_len else []
            older = older[-cfg.bank_max:]
            bank = _pad(older, cfg.bank_max)
            bank_mask = [i >= len(bank) - len(older) for i in range(cfg.bank_max)]
            samples.append(TrainSample(
                torch.tensor(ctx, dtype=torch.long),
                torch.tensor(bank, dtype=torch.long),
                torch.tensor(bank_mask, dtype=torch.bool),
                int(u[t]),
            ))
    return samples


def split_history(train_users, heldout_targets, cfg: DataConfig):
    """LCF single-target evaluation: input from the full training history,
    target = first held-out item.  Users without a target are skipped."""
    samples = []
    for u_train, u_hold in zip(train_users, heldout_targets):
        if u_hold is None or len(u_hold) == 0:
            continue
        ctx = _pad(u_train[-cfg.recent_len:], cfg.recent_len)
        older = u_train[:-cfg.recent_len] if len(u_train) > cfg.recent_len else []
        older = older[-cfg.bank_max:]
        bank = _pad(older, cfg.bank_max)
        bank_mask = [i >= len(bank) - len(older) for i in range(cfg.bank_max)]
        samples.append(TrainSample(
            torch.tensor(ctx, dtype=torch.long),
            torch.tensor(bank, dtype=torch.long),
            torch.tensor(bank_mask, dtype=torch.bool),
            int(u_hold[0]),
        ))
    return samples


def domain_vocab(domain: str) -> int:
    """Embedding-table size after the +1 shift (0 = padding)."""
    d = DATASETS[domain]
    if d["kind"] == "mind-pt":
        import torch
        p = Path(d["data_dir"])
        return torch.load(p / "MIND_llm2vec.pt",
                          map_location="cpu", weights_only=True).shape[0]
    _, _, _, vocab = load_domain(DataConfig(domain=domain))
    return vocab + 1


def load_all(cfg: DataConfig, seed: int = 0):
    """Return (train_samples, val_samples, test_samples, vocab_size).

    Item ids are shifted by 1 on load: 0 is reserved for padding,
    real items are 1..vocab-1.  This is required because some domains
    (ML-1M reczoo) use 0 as a real item id.

    For kind=mind-pt this delegates to load_impressions_all, which keeps
    the MIND impression protocol (each eval impression uses its own
    frozen history, so temporal leakage is impossible).
    """
    if DATASETS[cfg.domain]["kind"] == "mind-pt":
        return load_impressions_all(cfg, seed=seed)

    train_users, val_users, test_users, vocab = load_domain(cfg)
    shift = lambda users: [[x + 1 for x in u] if u is not None else None
                           for u in users]
    train_users = shift(train_users)
    val_users = shift(val_users)
    test_users = shift(test_users)
    vocab += 1  # slot 0 reserved for padding
    rng = np.random.default_rng(seed)
    train = make_train_dataset(train_users, cfg, rng)
    val = split_history(train_users, val_users, cfg)
    test = split_history(train_users, test_users, cfg)
    return train, val, test, vocab


# ---------------------------------------------------------------------------
# MIND-small impression-based protocol (news, real LLM2Vec semantics)
# ---------------------------------------------------------------------------

def _load_mind_pt(p: Path, name: str):
    import torch
    return torch.load(p / name, map_location="cpu", weights_only=False)


def load_impressions_all(cfg: DataConfig, seed: int = 0):
    """MIND-small data under the frozen-impression protocol.

    - TRAIN: user histories are rebuilt by merging each impression's
      history with the impressions themselves (in time order); sampled
      next-item objectives over these histories.
    - VAL/TEST: each evaluation impression carries its OWN frozen
      history (the exact clicks before that impression).  Targets are
      the positive impressions.  Val split = selection_ids, test split
      = final_ids (frozen, mutually exclusive, model selection stays
      blind to the test impressions).

    The frozen LLM2Vec semantic table is loaded separately by
    content.content_basis_for_domain (which detects MIND_llm2vec.pt in
    the domain data dir), so this function returns the same 4-tuple as
    the other domains: (train, val, test, vocab).
    """
    import torch
    p = Path(cfg.resolved_dir())
    train_imps = _load_mind_pt(p, "mind_behaviors_train.pt")
    valid_imps = _load_mind_pt(p, "mind_behaviors_valid.pt")
    selection_ids = set((p / "selection_ids.txt").read_text(
        encoding="utf-8").split())
    test_ids = set((p / "final_ids.txt").read_text(
        encoding="utf-8").split())

    def pos_target(imp):
        for item, label in imp["impressions"]:
            if label == 1:
                return int(item)
        return None

    # ---- train histories: history + its own impressions, time-ordered
    user_events: dict[int, list] = {}
    for imp in train_imps:
        uid = int(imp["user_id"])
        t = imp["time"]
        ev = user_events.setdefault(uid, [])
        ev.append((t, "h", list(imp["history"])))
        for item, _ in imp["impressions"]:
            ev.append((t, "i", int(item)))
    train_users = []
    for uid, ev in user_events.items():
        ev.sort(key=lambda x: (x[0], 0 if x[1] == "h" else 1))
        merged: list[int] = []
        seen: set[int] = set()
        for _, kind, payload in ev:
            items = payload if kind == "h" else [payload]
            for it in items:
                it = int(it)
                if it not in seen:
                    seen.add(it)
                    merged.append(it)
        train_users.append(merged)
    train = make_train_dataset(train_users, cfg, np.random.default_rng(seed))

    # ---- eval: impression-level, each with its own frozen history
    def imp_samples(impls, imp_id_set):
        out = []
        for imp in impls:
            if str(imp["imp_id"]) not in imp_id_set:
                continue
            tgt = pos_target(imp)
            if tgt is None:
                continue
            ctx = _pad(imp["history"][-cfg.recent_len:], cfg.recent_len)
            older = (imp["history"][:-cfg.recent_len]
                     if len(imp["history"]) > cfg.recent_len else [])
            older = older[-cfg.bank_max:]
            bank = _pad(older, cfg.bank_max)
            mask = [i >= len(bank) - len(older) for i in range(cfg.bank_max)]
            out.append(TrainSample(
                torch.tensor(ctx, dtype=torch.long),
                torch.tensor(bank, dtype=torch.long),
                torch.tensor(mask, dtype=torch.bool),
                int(tgt),
            ))
        return out

    val = imp_samples(valid_imps, selection_ids)
    test = imp_samples(valid_imps, test_ids)
    # LLM2Vec table has item_num+1 rows (0 = padding); ids are 1-based
    vocab = _load_mind_pt(p, "MIND_llm2vec.pt").shape[0]
    return train, val, test, vocab
