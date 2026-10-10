"""Darcy flow (Geo-FNO release) as a static, time-independent node regression.

Task:  -div(a(x) grad u(x)) = f   on the unit square.
Input  = piecewise-constant permeability field a, one scalar per node.
Target = pressure u, one scalar per node.

Preprocessing follows Transolver's exp_darcy.py so relative L2 is directly
comparable: downsample [::r, ::r] to s = (421-1)//r + 1 (r=5 -> 85), 1000 train
from smooth1.mat, 200 test from smooth2.mat, pos = meshgrid on [0,1]^2.

Validation: Transolver provides no validation split. For hyperparameter search
we carve `nval` samples off the END of the training file, so the test set is
never used for model selection. With nval=0 the split is exactly upstream's.

Memory: each .mat holds five 1024x421x421 float64 arrays = 7.3 GB. We read
coeff and sol one at a time with variable_names and downsample immediately.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Optional

import numpy as np
import scipy.io as scio
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data


def _load_var(path: Path, key: str, n: int, r: int, s: int) -> torch.Tensor:
    """Read one variable, subsample, return [n, s*s] float32."""
    try:
        d = scio.loadmat(str(path), variable_names=(key,))
        arr = d[key]
    except NotImplementedError:
        import h5py
        with h5py.File(str(path), "r") as f:
            a = f[key][()]
        arr = np.transpose(a, axes=tuple(range(a.ndim - 1, -1, -1)))
        d = None

    sub = arr[:n, ::r, ::r][:, :s, :s]
    out = torch.from_numpy(np.ascontiguousarray(sub)).float().reshape(len(sub), -1)
    del arr, sub, d
    gc.collect()
    return out


class DarcyDataset(Dataset):
    """One sample = one (a, u) pair on a shared 85x85 grid."""

    def __init__(
        self,
        train_path: str,
        test_path: str,
        split: str = "train",
        downsample: int = 5,
        resolution: int = 421,
        ntrain: int = 1000,
        ntest: int = 200,
        nval: int = 0,
        max_samples: Optional[int] = None,
    ):
        if split not in ("train", "valid", "test"):
            raise ValueError(f"split must be train/valid/test, got {split!r}")
        if split == "valid" and nval <= 0:
            raise ValueError("split='valid' requires nval > 0")

        r = int(downsample)
        s = int((resolution - 1) // r) + 1

        if split == "test":
            path, n_read = Path(test_path), ntest
        else:
            path, n_read = Path(train_path), ntrain
        if not path.exists():
            raise FileNotFoundError(f"Darcy .mat not found: {path}")

        a = _load_var(path, "coeff", n_read, r, s)
        u = _load_var(path, "sol", n_read, r, s)

        # Carve the validation split off the END of the training file.
        if split == "train" and nval > 0:
            a, u = a[: ntrain - nval], u[: ntrain - nval]
        elif split == "valid":
            a, u = a[ntrain - nval:], u[ntrain - nval:]

        if max_samples is not None:
            a, u = a[:max_samples], u[:max_samples]

        self.a, self.u = a, u

        g = np.linspace(0.0, 1.0, s)
        gx, gy = np.meshgrid(g, g)
        self.pos = torch.tensor(np.c_[gx.ravel(), gy.ravel()], dtype=torch.float)

        self.s = s
        self.split = split
        self.n_nodes = s * s

    def __len__(self) -> int:
        return self.a.shape[0]

    def __getitem__(self, i: int) -> Data:
        return Data(x=self.a[i].unsqueeze(-1),
                    y=self.u[i].unsqueeze(-1),
                    pos=self.pos)

    def __repr__(self) -> str:
        return (f"DarcyDataset(split={self.split}, n={len(self)}, "
                f"grid={self.s}x{self.s}, nodes={self.n_nodes})")
