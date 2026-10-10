"""Geo-FNO elasticity benchmark as a static point-cloud regression.

Task: estimate the internal stress of a unit cell with a random void, given
only the discretised point positions. 972 points per sample, no connectivity
of any kind -- the setting the mesh-native warp was built for, and one where a
graph-based method must first synthesise a graph.

Preprocessing follows Transolver's exp_elas.py:
  - Random_UnitCell_XY_10.npy   -> permute(2,0,1) -> [N, 972, 2]  input
  - Random_UnitCell_sigma_10.npy-> permute(1,0)   -> [N, 972]     target
  - train = first 1000 samples, test = LAST 200 samples
  - input is geometry only (fun_dim = 0 upstream); target normalised from the
    train split and predictions decoded before scoring

Validation: carved off the end of the training range, leaving test untouched.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data


class ElasticityDataset(Dataset):
    """One sample = one unit cell. Input = point positions, target = stress."""

    def __init__(
        self,
        root: str,
        split: str = "train",
        ntrain: int = 1000,
        ntest: int = 200,
        nval: int = 0,
        max_samples: Optional[int] = None,
    ):
        if split not in ("train", "valid", "test"):
            raise ValueError(f"split must be train/valid/test, got {split!r}")
        if split == "valid" and nval <= 0:
            raise ValueError("split='valid' requires nval > 0")

        root = Path(root)
        sigma = np.load(root / "Random_UnitCell_sigma_10.npy")   # [972, N]
        xy = np.load(root / "Random_UnitCell_XY_10.npy")         # [972, 2, N]

        u_all = torch.tensor(sigma, dtype=torch.float).permute(1, 0)       # [N, 972]
        a_all = torch.tensor(xy, dtype=torch.float).permute(2, 0, 1)       # [N, 972, 2]

        if split == "test":
            sl = slice(len(u_all) - ntest, len(u_all))
        elif split == "valid":
            sl = slice(ntrain - nval, ntrain)
        else:
            sl = slice(0, ntrain - nval)

        self.a, self.u = a_all[sl], u_all[sl]
        if max_samples is not None:
            self.a, self.u = self.a[:max_samples], self.u[:max_samples]

        self.split = split
        self.n_nodes = self.a.shape[1]
        self.n_total = len(u_all)

    def __len__(self) -> int:
        return self.a.shape[0]

    def __getitem__(self, i: int) -> Data:
        # Geometry is the input and also the sampling domain, as upstream
        # (TensorDataset(xy, xy, sigma) with fun_dim=0).
        c = self.a[i]
        return Data(x=c, y=self.u[i].unsqueeze(-1), pos=c)

    def __repr__(self) -> str:
        return (f"ElasticityDataset(split={self.split}, n={len(self)}, "
                f"nodes={self.n_nodes}, pool={self.n_total})")
