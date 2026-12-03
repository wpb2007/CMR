



















from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class DataConfig:
    domain: str = "ml-1m"
    recent_len: int = 20
    bank_max: int = 256
    n_train_targets: int = 8
    min_hist_len: int = 10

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






def _load_json_users(path: Path) -> list[list[int]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_lcf_txt(path: Path, key: bool = False):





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

    return _load_lcf_txt(path, key=key)


def load_domain(cfg: DataConfig):











    d = DATASETS[cfg.domain]
    p = Path(d["data_dir"])
    if d["kind"] == "json":
        train_users = _load_json_users(p / "train.json")
        val_users = _load_json_users(p / "val.json")
        test_users = _load_json_users(p / "test.json")
        assert len(train_users) == len(val_users) == len(test_users)
    else:


        train_by_uid = _load_lcf_txt(p / "train.txt", key=True)
        test_by_uid = _load_lcf_test(p / "test.txt", key=True)
        common = [u for u in sorted(train_by_uid) if u in test_by_uid]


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






class TrainSample:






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

    d = DATASETS[domain]
    if d["kind"] == "mind-pt":
        import torch
        p = Path(d["data_dir"])
        return torch.load(p / "MIND_llm2vec.pt",
                          map_location="cpu", weights_only=True).shape[0]
    _, _, _, vocab = load_domain(DataConfig(domain=domain))
    return vocab + 1


def load_all(cfg: DataConfig, seed: int = 0):










    if DATASETS[cfg.domain]["kind"] == "mind-pt":
        return load_impressions_all(cfg, seed=seed)

    train_users, val_users, test_users, vocab = load_domain(cfg)
    shift = lambda users: [[x + 1 for x in u] if u is not None else None
                           for u in users]
    train_users = shift(train_users)
    val_users = shift(val_users)
    test_users = shift(test_users)
    vocab += 1
    rng = np.random.default_rng(seed)
    train = make_train_dataset(train_users, cfg, rng)
    val = split_history(train_users, val_users, cfg)
    test = split_history(train_users, test_users, cfg)
    return train, val, test, vocab






def _load_mind_pt(p: Path, name: str):
    import torch
    return torch.load(p / name, map_location="cpu", weights_only=False)


def load_impressions_all(cfg: DataConfig, seed: int = 0):
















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

    vocab = _load_mind_pt(p, "MIND_llm2vec.pt").shape[0]
    return train, val, test, vocab
