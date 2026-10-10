"""Hydra entry point for static (time-independent) benchmarks.

Usage:
    python train_static.py data=darcy model=flowers_darcy train=static
"""

from pathlib import Path

import hydra
import wandb
from omegaconf import DictConfig, OmegaConf

from flowers_gnn.training.static_trainer import StaticTrainer


@hydra.main(config_path="configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    wandb.init(
        project=cfg.experiment.project,
        name=cfg.experiment.name,
        mode=cfg.experiment.wandb_mode,
        config=OmegaConf.to_container(cfg, resolve=True),
        dir=str(Path(cfg.output_dir)),
    )
    trainer = StaticTrainer(cfg)
    try:
        trainer.train()
    finally:
        wandb.finish()


if __name__ == "__main__":
    main()
