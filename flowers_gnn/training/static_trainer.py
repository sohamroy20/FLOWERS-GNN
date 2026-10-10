"""Trainer for static (time-independent) PDE benchmarks: Darcy, Airfoil.

Separate from training/trainer.py, which is built around autoregressive rollout
and produced the CylinderFlow, Heat and Wave results. One architecture, two
task heads.

Recipe mirrors Transolver's exp_darcy.py: AdamW, OneCycleLR stepped per batch,
grad-norm clipping, scalar normalisation from the train split, relative L2 in
physical units, plus 0.1 * a central-difference derivative term.

Model selection: when data.nval > 0 the loop reports VALIDATION error (carved
from the training file) and evaluates the test set exactly once, at the end.
With nval = 0 the split is upstream's and valid aliases test.
"""

from __future__ import annotations

import time
from pathlib import Path

import hydra
import torch
import torch.nn.functional as F
import wandb
from omegaconf import DictConfig, OmegaConf
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from flowers_gnn.data.airfoil_dataset import AirfoilDataset
from flowers_gnn.data.darcy_dataset import DarcyDataset
from flowers_gnn.data.elasticity_dataset import ElasticityDataset

DATASETS = {"darcy": DarcyDataset, "airfoil": AirfoilDataset,
            "elasticity": ElasticityDataset}


class IdentityTransformer:
    """No-op normaliser, for benchmarks whose upstream uses none."""

    def to(self, device): return self

    def encode(self, x): return x

    def decode(self, x): return x

    mean = float('nan')
    std = float('nan')


class UnitTransformer:
    """Scalar mean/std over all samples and nodes. Mirrors Transolver's."""

    def __init__(self, x: torch.Tensor):
        self.mean = x.mean()
        self.std = x.std() + 1e-8

    def to(self, device):
        self.mean = self.mean.to(device)
        self.std = self.std.to(device)
        return self

    def encode(self, x): return (x - self.mean) / self.std

    def decode(self, x): return x * self.std + self.mean


def relative_l2(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-sample ||pred - target||_2 / ||target||_2, summed over the batch."""
    b = pred.shape[0]
    diff = torch.norm(pred.reshape(b, -1) - target.reshape(b, -1), p=2, dim=1)
    denom = torch.norm(target.reshape(b, -1), p=2, dim=1)
    return (diff / denom).sum()


def central_diff(x: torch.Tensor, h: float, s: int):
    """Central differences on a square grid. x: [B, N, 1]."""
    x = x.reshape(x.shape[0], s, s, x.shape[-1])
    x = F.pad(x, (0, 0, 1, 1, 1, 1), mode="constant", value=0.0)
    gx = (x[:, 1:-1, 2:, :] - x[:, 1:-1, :-2, :]) / (2 * h)
    gy = (x[:, 2:, 1:-1, :] - x[:, :-2, 1:-1, :]) / (2 * h)
    return gx, gy


class StaticTrainer:
    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self.device = (torch.device("cuda") if torch.cuda.is_available()
                       else torch.device("cpu"))
        print(f"Using device: {self.device}")
        torch.manual_seed(cfg.experiment.seed)

        d = cfg.data
        nval = int(d.get("nval", 0))
        kind = d.get("dataset", "darcy")
        DS = DATASETS[kind]

        # Everything in the data config that isn't loader or trainer metadata
        # is a dataset argument, so each dataset declares its own knobs.
        SKIP = {"name", "dataset", "batch_size", "num_workers", "normalize"}
        common = {k: v for k, v in
                  OmegaConf.to_container(d, resolve=True).items()
                  if k not in SKIP}
        common["nval"] = nval

        self.train_set = DS(split="train", **common)
        self.test_set = DS(split="test", **common)
        self.valid_set = (DS(split="valid", **common) if nval > 0
                          else self.test_set)
        self.tuning = nval > 0
        print(self.train_set); print(self.valid_set); print(self.test_set)
        print(f"model selection on: {'VALIDATION (test held out)' if self.tuning else 'TEST (upstream split)'}")

        # Only square-grid datasets (Darcy) support the derivative term.
        self.s = getattr(self.train_set, "s", None)
        self.dx = (1.0 / self.s) if self.s else None
        self.n_train = len(self.train_set)
        self.n_valid = len(self.valid_set)
        self.n_test = len(self.test_set)

        if bool(d.get("normalize", True)):
            self.x_norm = UnitTransformer(self.train_set.a).to(self.device)
            self.y_norm = UnitTransformer(self.train_set.u).to(self.device)
            print(f"norm: a mean {self.x_norm.mean:.4f} std {self.x_norm.std:.4f} | "
                  f"u mean {self.y_norm.mean:.6f} std {self.y_norm.std:.6f}")
        else:
            self.x_norm = IdentityTransformer()
            self.y_norm = IdentityTransformer()
            print("norm: disabled (matching upstream)")

        mk = lambda ds, sh: DataLoader(ds, batch_size=d.batch_size, shuffle=sh,
                                       num_workers=d.num_workers)
        self.train_loader = mk(self.train_set, True)
        self.valid_loader = mk(self.valid_set, False)
        self.test_loader = mk(self.test_set, False)

        self.model = hydra.utils.instantiate(cfg.model.net).to(self.device)
        n_params = sum(p.numel() for p in self.model.parameters())
        print(f"Model {cfg.model.name}: {n_params:,} params")

        self.optimizer = hydra.utils.instantiate(cfg.train.optimizer,
                                                 params=self.model.parameters())
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=cfg.train.optimizer.lr,
            epochs=cfg.train.epochs,
            steps_per_epoch=len(self.train_loader),
        )
        self.clip = cfg.train.get("max_grad_norm", 0.1)
        self.deriv_weight = cfg.train.get("deriv_weight", 0.1)

        self.output_dir = Path(cfg.output_dir)
        (self.output_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        self.best_rel_l2 = float("inf")
        self.start_epoch = 1

        resume = cfg.get("resume_from", None)
        if resume:
            self._load_checkpoint(Path(resume))

    def _forward_physical(self, batch: Batch):
        b = batch.num_graphs
        batch.x = self.x_norm.encode(batch.x)
        raw = self.model(batch)
        pred = self.y_norm.decode(raw).reshape(b, -1)
        target = batch.y.reshape(b, -1)
        return pred, target

    def train_step(self, batch: Batch) -> float:
        batch = batch.to(self.device)
        pred, target = self._forward_physical(batch)
        b = pred.shape[0]

        l2 = relative_l2(pred, target)
        loss = l2
        if self.deriv_weight > 0 and self.s is not None:
            p = pred.reshape(b, self.s, self.s, 1)[:, 1:-1, 1:-1, :]
            p = F.pad(p.permute(0, 3, 1, 2), (1, 1, 1, 1), "constant", 0)
            p = p.permute(0, 2, 3, 1).reshape(b, -1, 1)
            gx_p, gy_p = central_diff(p, self.dx, self.s)
            gx_t, gy_t = central_diff(target.unsqueeze(-1), self.dx, self.s)
            loss = loss + self.deriv_weight * (relative_l2(gx_p, gx_t)
                                               + relative_l2(gy_p, gy_t))

        self.optimizer.zero_grad()
        loss.backward()
        if self.clip:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()
        self.scheduler.step()
        return l2.item()

    @torch.inference_mode()
    def evaluate(self, loader=None, n=None) -> float:
        self.model.eval()
        loader = self.valid_loader if loader is None else loader
        n = self.n_valid if n is None else n
        total = 0.0
        for batch in loader:
            batch = batch.to(self.device)
            pred, target = self._forward_physical(batch)
            total += relative_l2(pred, target).item()
        return total / n

    def train(self):
        val_rel = float("nan")
        for epoch in range(self.start_epoch, self.cfg.train.epochs + 1):
            self.model.train()
            t0, total = time.time(), 0.0
            for batch in self.train_loader:
                total += self.train_step(batch)
            train_rel = total / self.n_train
            val_rel = self.evaluate()
            tag = "valid" if self.tuning else "test"

            print(f"[epoch {epoch}] train relL2 {train_rel:.6f}  "
                  f"{tag} relL2 {val_rel:.6f}  ({time.time() - t0:.1f}s)")
            wandb.log({"epoch": epoch,
                       "train/rel_l2": train_rel,
                       f"{tag}/rel_l2": val_rel,
                       "lr": self.scheduler.get_last_lr()[0]}, step=epoch)

            self.best_rel_l2 = min(self.best_rel_l2, val_rel)
            if epoch % self.cfg.train.checkpoint.save_every_n_epochs == 0:
                self.save_checkpoint(epoch, val_rel)

        # Test set touched exactly once, after training is complete.
        test_rel = self.evaluate(self.test_loader, self.n_test)
        self.save_checkpoint(self.cfg.train.epochs, val_rel, tag="final")
        wandb.log({"final/test_rel_l2": test_rel,
                   "final/valid_rel_l2": val_rel})
        print(f"Training complete.")
        print(f"  final {'valid' if self.tuning else 'test'} relL2: {val_rel:.6f} "
              f"(best seen {self.best_rel_l2:.6f})")
        print(f"  FINAL TEST relL2: {test_rel:.6f}")

    def save_checkpoint(self, epoch: int, rel_l2: float, tag: str = "epoch"):
        path = self.output_dir / "checkpoints" / f"{tag}_{epoch}.pt"
        torch.save({"epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "scheduler_state_dict": self.scheduler.state_dict(),
                    "rel_l2": rel_l2,
                    "cfg": OmegaConf.to_container(self.cfg, resolve=True)}, path)
        return path

    def _load_checkpoint(self, path: Path):
        print(f"Resuming from {path}")
        ckpt = torch.load(path, weights_only=False, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        self.start_epoch = ckpt["epoch"] + 1
        self.best_rel_l2 = ckpt.get("rel_l2", float("inf"))
