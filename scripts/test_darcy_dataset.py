"""Load the Darcy dataset, check shapes and statistics, run one model forward."""
import os
import torch
from torch_geometric.loader import DataLoader
from flowers_gnn.data.darcy_dataset import DarcyDataset
from flowers_gnn.models.flowers_mesh import FlowersMesh

B = os.path.expanduser("~/thesis/Flowers-GNN/data/benchmarks/darcy")
kw = dict(train_path=f"{B}/piececonst_r421_N1024_smooth1.mat",
          test_path=f"{B}/piececonst_r421_N1024_smooth2.mat")

train = DarcyDataset(split="train", **kw)
test = DarcyDataset(split="test", **kw)
print(train); print(test)

d = train[0]
print("sample:", {k: tuple(v.shape) for k, v in d})
print(f"a: mean {train.a.mean():.4f} std {train.a.std():.4f} "
      f"min {train.a.min():.4f} max {train.a.max():.4f}")
print(f"u: mean {train.u.mean():.6f} std {train.u.std():.6f} "
      f"min {train.u.min():.6f} max {train.u.max():.6f}")
print("unique a values (first sample):", torch.unique(train.a[0]).tolist()[:6])

loader = DataLoader(train, batch_size=4, shuffle=False)
batch = next(iter(loader))
print("batch:", batch)

model = FlowersMesh(latent_dim=64, num_blocks=2, num_heads=8,
                    n_fields=1, use_node_type=False)
print("params:", f"{sum(p.numel() for p in model.parameters()):,}")
with torch.no_grad():
    out = model(batch)
print("forward out:", tuple(out.shape), "expected:", (batch.x.shape[0], 1))
assert out.shape == batch.y.shape, "output shape mismatch"
print("OK")
