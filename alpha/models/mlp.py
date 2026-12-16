"""L3 rung: feed-forward network in the style of Gu, Kelly & Xiu (2020) NN3.

Hidden layers with batch-norm and ReLU, an L1 penalty on all weights, Adam, early stopping on the
fold's validation MSE, and an average over several seeds. Runs on CUDA when available (or the
``device`` given); seeding and ``cudnn.deterministic`` make CPU runs reproducible.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from alpha.models.base import FoldData, register_model


def _net(n_in: int, hidden: Sequence[int]) -> Any:
    from torch import nn

    layers: list[nn.Module] = []
    width = n_in
    for h in hidden:
        layers += [nn.Linear(width, h), nn.BatchNorm1d(h), nn.ReLU()]
        width = h
    layers.append(nn.Linear(width, 1))
    return nn.Sequential(*layers)


@register_model("mlp")
class MLPModel:
    """Seed-averaged MLP regressor."""

    def __init__(self, l1: float = 1e-5, hidden: Sequence[int] = (32, 16, 8), lr: float = 1e-3,
                 batch: int = 10_000, patience: int = 5, max_epochs: int = 100, seeds: int = 10,
                 device: str | None = None) -> None:
        self.l1, self.hidden, self.lr, self.batch = float(l1), [int(h) for h in hidden], float(lr), int(batch)
        self.patience, self.max_epochs, self.seeds = int(patience), int(max_epochs), int(seeds)
        self.device = device
        self.states: list[dict[str, Any]] = []
        self.n_in = 0
        self.epochs_run: list[int] = []

    def _device(self) -> Any:
        import torch

        return torch.device(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def _fit_one(self, seed: int, train: FoldData, valid: FoldData) -> tuple[dict[str, Any], int]:
        import torch

        torch.manual_seed(seed)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        dev = self._device()
        net = _net(self.n_in, self.hidden).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        xt, yt = torch.as_tensor(train.X, device=dev), torch.as_tensor(train.y, device=dev)
        xv, yv = torch.as_tensor(valid.X, device=dev), torch.as_tensor(valid.y, device=dev)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        best, best_state, bad, epoch = float("inf"), None, 0, 0
        for epoch in range(1, self.max_epochs + 1):
            net.train()
            order = torch.randperm(len(xt), generator=gen).to(dev)
            for start in range(0, len(xt), self.batch):
                idx = order[start:start + self.batch]
                if len(idx) < 2:
                    continue
                opt.zero_grad()
                loss = torch.mean((net(xt[idx]).squeeze(1) - yt[idx]) ** 2)
                penalty = sum(p.abs().sum() for n, p in net.named_parameters() if n.endswith("weight") and p.dim() == 2)
                (loss + self.l1 * penalty).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                vloss = float(torch.mean((net(xv).squeeze(1) - yv) ** 2))
            if vloss < best - 1e-12:
                best, bad = vloss, 0
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        assert best_state is not None
        return best_state, epoch

    def fit(self, train: FoldData, valid: FoldData) -> MLPModel:
        self.n_in = train.X.shape[1]
        self.states, self.epochs_run = [], []
        for seed in range(self.seeds):
            state, epochs = self._fit_one(seed, train, valid)
            self.states.append(state)
            self.epochs_run.append(epochs)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        import torch

        dev = self._device()
        x = torch.as_tensor(np.asarray(X, dtype="float32"), device=dev)
        out = np.zeros(len(X))
        for state in self.states:
            net = _net(self.n_in, self.hidden).to(dev)
            net.load_state_dict(state)
            net.eval()
            with torch.no_grad():
                out += np.concatenate([net(x[s:s + 100_000]).squeeze(1).cpu().numpy()
                                       for s in range(0, len(x), 100_000)]) if len(x) else np.zeros(0)
        return out / max(len(self.states), 1)

    def save(self, path: Path) -> None:
        import torch

        torch.save({"states": self.states, "n_in": self.n_in, "hidden": self.hidden, "epochs": self.epochs_run},
                   Path(path).with_suffix(".pt"))

    @classmethod
    def load(cls, path: Path) -> MLPModel:
        import torch

        blob = torch.load(Path(path).with_suffix(".pt"), weights_only=True)
        m = cls(hidden=blob["hidden"], seeds=len(blob["states"]))
        m.states, m.n_in, m.epochs_run = blob["states"], blob["n_in"], list(blob["epochs"])
        return m
