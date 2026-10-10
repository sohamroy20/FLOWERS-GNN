"""Geo-FNO transonic airfoil (NACA) as a static node regression.

Task: predict the Mach number field over a body-fitted C-mesh from the mesh
geometry alone. Input per node is its (x, y) coordinate; target is Q[:, 4].

NOT the MeshGraphNets airfoil dataset (TFRecords), and NOT AirfRANS. This is
the Geo-FNO release used in Transolver's six-benchmark table.

Preprocessing follows Transolver's exp_airfoil.py exactly:
  - X and Y stacked to give [N, 221, 51, 2]; downsamplex = downsampley = 1,
    so s1 = 221, s2 = 51 and 11,271 nodes per sample
  - train = samples 0:1000, test = samples 1000:1200, SAME file
  - no normalisation and no derivative loss upstream (unlike Darcy)

Validation: carved off the END of the training range, so test is untouched
during model selection. nval = 0 reproduces the upstream split.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data


class AirfoilDataset(Dataset):
    """One sample = one airfoil. Input = node coordinates, target = Mach."""

    def __init__(
        self,
        root: str,
        split: str = "train",
        downsamplex: int = 1,
        downsampley: int = 1,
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
        r1, r2 = int(downsamplex), int(downsampley)
        s1 = int((221 - 1) // r1) + 1
        s2 = int((51 - 1) // r2) + 1

        # Only the slice we need is materialised; mmap keeps peak memory low.
        if split == "test":
            lo, hi = ntrain, ntrain + ntest
        elif split == "valid":
            lo, hi = ntrain - nval, ntrain
        else:
            lo, hi = 0, ntrain - nval

        def load(name):
            a = np.load(root / f"NACA_Cylinder_{name}.npy", mmap_mode="r")
            return np.ascontiguousarray(a[lo:hi])

        X = load("X")[:, ::r1, ::r2][:, :s1, :s2]
        Y = load("Y")[:, ::r1, ::r2][:, :s1, :s2]
        Q = np.ascontiguousarray(
            np.load(root / "NACA_Cylinder_Q.npy", mmap_mode="r")[lo:hi, 4]
        )[:, ::r1, ::r2][:, :s1, :s2]

        coords = np.stack([X, Y], axis=-1)              # [n, s1, s2, 2]
        n = coords.shape[0]
        self.a = torch.from_numpy(coords).float().reshape(n, -1, 2)   # [n, N, 2]
        self.u = torch.from_numpy(Q).float().reshape(n, -1)           # [n, N]

        if max_samples is not None:
            self.a, self.u = self.a[:max_samples], self.u[:max_samples]

        self.split = split
        self.n_nodes = s1 * s2
        self.s1, self.s2 = s1, s2

    def __len__(self) -> int:
        return self.a.shape[0]

    def __getitem__(self, i: int) -> Data:
        # Geometry is per-sample here: every airfoil has its own mesh, so pos
        # and the input features are the same tensor. That is upstream's setup
        # (TensorDataset(x, x, y) with fun_dim=0) and is the point of the task:
        # the model must infer the flow from the shape alone.
        c = self.a[i]
        return Data(x=c, y=self.u[i].unsqueeze(-1), pos=c)

    def __repr__(self) -> str:
        return (f"AirfoilDataset(split={self.split}, n={len(self)}, "
                f"mesh={self.s1}x{self.s2}, nodes={self.n_nodes})")
