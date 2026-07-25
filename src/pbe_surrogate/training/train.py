"""
Train the CSD surrogate on a generated dataset.

    python -m pbe_surrogate.data.generate --n 1500 --out data/dataset.npz
    python -m pbe_surrogate.training.train --data data/dataset.npz \
        --lr 5e-4 --epochs 600
"""
from __future__ import annotations
import argparse
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader, random_split

from ..models.surrogate import CSDSurrogate


def load_dataset(path: str):
    d = np.load(path, allow_pickle=True)
    X = torch.tensor(d["X"], dtype=torch.float32)
    Y = torch.tensor(d["Y"], dtype=torch.float32)
    return X, Y, d["x_grid"]


def evaluate(model: CSDSurrogate, loader: DataLoader) -> dict[str, float]:
    """Report interpretable held-out metrics rather than the raw training loss.

    Relative L2 error on the CSD is directly comparable across samples, unlike
    an MSE computed in normalized log-space.
    """
    model.eval()
    rel_errs, abs_csd, n = 0.0, 0.0, 0
    with torch.no_grad():
        for xb, yb in loader:
            pred = model(xb)
            rel_errs += (torch.linalg.norm(pred - yb, dim=1)
                         / torch.linalg.norm(yb, dim=1).clamp_min(1e-12)).sum().item()
            abs_csd += torch.abs(pred - yb).mean(dim=1).sum().item()
            n += xb.size(0)
    return {"rel_L2": rel_errs / n, "mae_csd": abs_csd / n}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, default="data/dataset.npz")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--out", type=str, default="artifacts/surrogate.pt")
    args = p.parse_args()

    torch.manual_seed(0)
    X, Y, _ = load_dataset(args.data)

    ds = TensorDataset(X, Y)
    n_val = max(1, int(0.2 * len(ds)))
    train_ds, val_ds = random_split(ds, [len(ds) - n_val, n_val],
                                    generator=torch.Generator().manual_seed(0))
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch)

    model = CSDSurrogate(n_inputs=X.shape[1], n_outputs=Y.shape[1])
    # fit normalizers on the TRAINING split only (avoid leaking val statistics)
    Xtr = torch.stack([train_ds[i][0] for i in range(len(train_ds))])
    Ytr = torch.stack([train_ds[i][1] for i in range(len(train_ds))])
    model.fit_normalizers(Xtr, Ytr)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    for epoch in range(args.epochs):
        model.train()
        for xb, yb in train_loader:
            opt.zero_grad()
            loss = model.loss(xb, yb)
            loss.backward()
            opt.step()
        sched.step()
        if (epoch + 1) % 25 == 0 or epoch == 0:
            m = evaluate(model, val_loader)
            print(f"epoch {epoch+1:4d} | val rel-L2 {m['rel_L2']:.4f} "
                  f"| val MAE(CSD) {m['mae_csd']:.3e}")

    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(model.state_dict(), args.out)
    final = evaluate(model, val_loader)
    print(f"done. held-out relative-L2 = {final['rel_L2']:.4f}. saved -> {args.out}")
    # Reference result: ~0.09 relative-L2 on held-out conditions with 1500
    # samples, lr 5e-4, 600 epochs. See scripts/evaluate_surrogate.py for the
    # accuracy-vs-speed comparison against the solver.


if __name__ == "__main__":
    main()
